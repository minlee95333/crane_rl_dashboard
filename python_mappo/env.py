from __future__ import annotations

from dataclasses import dataclass, asdict
import heapq
import math, random
from typing import Dict, List, Tuple, Optional

import numpy as np


def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


@dataclass
class Crane:
    id: str
    x: float
    y: float
    setup_x: float
    setup_y: float
    available: float = 0.0
    jobs: int = 0
    type: str = 'default'  # framework hook for multi-type support; see cfg['crane_types']


@dataclass
class Lift:
    id: str
    x: float
    y: float
    done: bool = False
    assigned: Optional[str] = None


class CraneSchedulingEnv:
    """Stage-1 crane scheduling env matching the browser prototype conventions.

    - one crane = one agent
    - action = candidate slot, not raw lift ID
    - actual lifting radius is crane/setup-centered: distance(setup point, lift)
    - hard interference = overlap of actual lifting radii; infeasible/masked/resolved
    - soft interference = overlap of user-configured crane working radii; reward shaping
    """

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.nC = int(cfg.get('num_cranes', 3))
        self.nL = int(cfg.get('num_lifts', 24))
        self.K = int(cfg.get('candidate_k', 5))
        self.fixed_duration = float(cfg.get('fixed_duration', 25.0))
        self.setup_time = float(cfg.get('setup_time', 10.0))
        self.crane_radius = float(cfg.get('crane_radius', 18.0))
        self.max_steps = int(cfg.get('max_steps', 220))
        r = cfg.get('reward', {})
        self.r_single = float(r.get('r_single', 10.0))
        self.r_all = float(r.get('r_all', 100.0))
        self.r_same = float(r.get('r_same', 3.0))
        self.p_idle = float(r.get('p_idle', -0.5))
        self.p_inter_soft = float(r.get('p_inter_soft', -3.0))
        self.p_time = float(r.get('p_time', -0.1))
        self.p_move = float(r.get('p_move', -0.02))
        # Multi-type framework: each Crane carries a `type` label, and reward coefficients
        # can be overridden per type via cfg['crane_types'][<name>]['reward']. Missing
        # overrides fall back to the globals above. With no `crane_types` configured
        # (current default), every crane resolves to the global values — numerically
        # identical to single-type training.
        self.default_crane_type = str(cfg.get('default_crane_type', 'default'))
        self._reward_keys = ('r_single', 'r_all', 'r_same', 'p_idle', 'p_inter_soft', 'p_time', 'p_move')
        self._global_reward = {k: float(getattr(self, k)) for k in self._reward_keys}
        self._reward_by_type: Dict[str, Dict[str, float]] = {}
        for tname, tcfg in (cfg.get('crane_types') or {}).items():
            type_r = ((tcfg or {}).get('reward') or {})
            merged = dict(self._global_reward)
            for k, v in type_r.items():
                if k in merged and v is not None:
                    merged[k] = float(v)
            self._reward_by_type[str(tname)] = merged
        self._lcg_state = 1
        self.reset(0)

    def _coef(self, ci: int, key: str) -> float:
        """Reward coefficient for crane index ci, key in self._reward_keys. Falls back to global."""
        t = self.cranes[ci].type if ci < len(self.cranes) else self.default_crane_type
        by = self._reward_by_type.get(t)
        return by[key] if by else self._global_reward[key]

    def _set_seed(self, seed: int):
        """Match the browser dashboard's makeRng(seed) LCG.

        JS uses uint32 arithmetic and rand(a,b)=a+rng()*(b-a). Keeping this
        generator here makes Python scenario seeds geometrically comparable with
        the browser dashboard.
        """
        self._lcg_state = int(seed or 1) & 0xFFFFFFFF

    def _rng(self) -> float:
        self._lcg_state = (1664525 * self._lcg_state + 1013904223) & 0xFFFFFFFF
        return self._lcg_state / 4294967296.0

    def _rand(self, a: float, b: float) -> float:
        return a + self._rng() * (b - a)

    def reset(self, seed: int = 0):
        self.rng = random.Random(seed)
        self._set_seed(seed)
        self.hard_mask_total = 0
        self.executed_hard_total = 0
        self.restricted_mask_total = 0
        self.restricted_executed_total = 0
        self.restricted_zones: List[Dict] = []
        self.step_count = 0
        self.events: List[Dict] = []
        # Memoize candidate_outcome by (crane id, crane state, lift index). Keys auto-invalidate
        # when the crane's setup position or available time changes (mutation in step()),
        # so we never serve stale results. Reset here to avoid unbounded growth across episodes.
        self._co_cache: Dict[Tuple, Dict] = {}
        anchor = self.cfg.get('anchor_layout') or {}
        anchor_cranes = anchor.get('cranes') or []
        anchor_lifts = anchor.get('lifts') or []
        if anchor_cranes and anchor_lifts:
            jitter = float(self.cfg.get('anchor_jitter', 5.0))
            anchor_zones = anchor.get('restrictedZones') or anchor.get('restricted_zones') or self.cfg.get('restricted_zones') or []
            self.restricted_zones = self._normalize_restricted_zones(anchor_zones)
            random_zones = self._maybe_random_restricted_zones()
            if random_zones is not None:
                self.restricted_zones = random_zones
            self.nC = len(anchor_cranes); self.nL = len(anchor_lifts)
            self.cranes = []
            for i, c in enumerate(anchor_cranes):
                ax, ay = float(c.get('x', 50.0)), float(c.get('y', 50.0))
                x, y = ax, ay
                for _ in range(200):
                    if jitter > 0:
                        x = min(92.0, max(8.0, ax + self._rand(-jitter, jitter)))
                        y = min(92.0, max(8.0, ay + self._rand(-jitter, jitter)))
                    if not self._point_in_restricted(x, y):
                        break
                self.cranes.append(Crane(str(c.get('id', f'C{i+1}')), x, y, x, y, type=str(c.get('type', self.default_crane_type))))
            self.lifts = []
            for i, l in enumerate(anchor_lifts):
                ax, ay = float(l.get('x', 50.0)), float(l.get('y', 50.0))
                if jitter > 0:
                    x = min(92.0, max(8.0, ax + self._rand(-jitter, jitter)))
                    y = min(92.0, max(8.0, ay + self._rand(-jitter, jitter)))
                else:
                    x, y = ax, ay
                self.lifts.append(Lift(str(l.get('id', f'L{i+1}')), x, y))
            return self.observe()
        self.restricted_zones = self._normalize_restricted_zones(self.cfg.get('restricted_zones') or self.cfg.get('restrictedZones') or [])
        random_zones = self._maybe_random_restricted_zones()
        if random_zones is not None:
            self.restricted_zones = random_zones
        # Match browser generateScenario(): cranes and lifts are uniform in the
        # 0-100 site coordinate frame, inside [8, 92].
        self.cranes = []
        for i in range(self.nC):
            for _ in range(200):
                x, y = self._rand(8.0, 92.0), self._rand(8.0, 92.0)
                if not self._point_in_restricted(x, y):
                    break
            self.cranes.append(Crane(f'C{i+1}', x, y, x, y, type=self.default_crane_type))
        self.lifts = [Lift(f'L{i+1}', self._rand(8.0, 92.0), self._rand(8.0, 92.0)) for i in range(self.nL)]
        return self.observe()


    def _normalize_restricted_zones(self, zones: Optional[List[Dict]]) -> List[Dict]:
        out = []
        for i, z in enumerate(zones or []):
            if (z.get('type') or 'rect') != 'rect':
                continue
            x1 = float(z.get('x1', z.get('x', 0)))
            y1 = float(z.get('y1', z.get('y', 0)))
            x2 = float(z.get('x2', x1 + float(z.get('w', 0))))
            y2 = float(z.get('y2', y1 + float(z.get('h', 0))))
            out.append({'id': str(z.get('id', f'RZ{i+1}')), 'type': 'rect',
                        'x1': min(x1, x2), 'y1': min(y1, y2), 'x2': max(x1, x2), 'y2': max(y1, y2)})
        return out

    def _maybe_random_restricted_zones(self) -> Optional[List[Dict]]:
        """If cfg.restricted_random.enabled is set, sample N rectangular zones using
        the same seeded LCG that places cranes/lifts (self._rng), so the same seed
        always produces the same zone layout — important for reproducible
        seen/validation/unseen evaluation under domain randomization.

        Returns None when randomization is off, so callers fall back to the static
        cfg.restricted_zones block. Returns [] when on but count_max <= 0.
        """
        block = self.cfg.get('restricted_random') or {}
        if not block.get('enabled'):
            return None
        try:
            cmin = max(0, int(block.get('count_min', 1)))
            cmax = max(cmin, int(block.get('count_max', cmin)))
            wmin = max(0.5, float(block.get('width_min', 8.0)))
            wmax = max(wmin, float(block.get('width_max', 20.0)))
            hmin = max(0.5, float(block.get('height_min', 8.0)))
            hmax = max(hmin, float(block.get('height_max', 20.0)))
        except (TypeError, ValueError):
            return None
        if cmax <= 0:
            return []
        # Inclusive integer in [cmin, cmax]
        n = cmin + int(self._rng() * (cmax - cmin + 1))
        n = max(cmin, min(cmax, n))
        site_lo, site_hi = 0.0, 100.0
        zones: List[Dict] = []
        for i in range(n):
            w = self._rand(wmin, wmax)
            h = self._rand(hmin, hmax)
            # Clamp top-left so the rectangle stays inside [0, 100].
            x1 = self._rand(site_lo, max(site_lo, site_hi - w))
            y1 = self._rand(site_lo, max(site_lo, site_hi - h))
            zones.append({'id': f'RZ{i+1}', 'type': 'rect',
                          'x1': x1, 'y1': y1, 'x2': x1 + w, 'y2': y1 + h})
        return zones

    def _point_in_restricted(self, x: float, y: float) -> bool:
        return any(z['x1'] <= x <= z['x2'] and z['y1'] <= y <= z['y2'] for z in self.restricted_zones)

    def _segment_intersects_rect(self, ax: float, ay: float, bx: float, by: float, z: Dict) -> bool:
        if self._point_in_rect(ax, ay, z) or self._point_in_rect(bx, by, z):
            return True
        edges = [((z['x1'], z['y1']), (z['x2'], z['y1'])), ((z['x2'], z['y1']), (z['x2'], z['y2'])),
                 ((z['x2'], z['y2']), (z['x1'], z['y2'])), ((z['x1'], z['y2']), (z['x1'], z['y1']))]
        return any(self._segments_intersect((ax, ay), (bx, by), p, q) for p, q in edges)

    def _point_in_rect(self, x: float, y: float, z: Dict) -> bool:
        return z['x1'] <= x <= z['x2'] and z['y1'] <= y <= z['y2']

    def _segments_intersect(self, p1, p2, q1, q2) -> bool:
        def orient(a, b, c):
            return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        def on(a, b, c):
            return min(a[0], b[0])-1e-9 <= c[0] <= max(a[0], b[0])+1e-9 and min(a[1], b[1])-1e-9 <= c[1] <= max(a[1], b[1])+1e-9
        o1, o2, o3, o4 = orient(p1,p2,q1), orient(p1,p2,q2), orient(q1,q2,p1), orient(q1,q2,p2)
        if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
            return True
        return (abs(o1) < 1e-9 and on(p1,p2,q1)) or (abs(o2) < 1e-9 and on(p1,p2,q2)) or (abs(o3) < 1e-9 and on(q1,q2,p1)) or (abs(o4) < 1e-9 and on(q1,q2,p2))

    def _path_blocked_by_restricted(self, ax: float, ay: float, bx: float, by: float) -> bool:
        return any(self._segment_intersects_rect(ax, ay, bx, by, z) for z in self.restricted_zones)

    def _shortest_accessible_path(self, start: Tuple[float, float], goal: Tuple[float, float]) -> Tuple[Optional[float], List[Tuple[float, float]]]:
        """Shortest visibility-graph path that avoids rectangular restricted zones.

        Stage-2 restricted-zone model: direct travel is preferred, but if the
        direct segment crosses a restricted rectangle, the crane may detour via
        rectangle-corner waypoints expanded by a small clearance. Returns
        (distance, path_points). None distance means no accessible path.
        """
        sx, sy = start; gx, gy = goal
        if self._point_in_restricted(sx, sy) or self._point_in_restricted(gx, gy):
            return None, []
        if not self.restricted_zones or not self._path_blocked_by_restricted(sx, sy, gx, gy):
            return dist(start, goal), [start, goal]
        clearance = float(self.cfg.get('restricted_clearance', 1.0))
        nodes = [start, goal]
        for z in self.restricted_zones:
            for px, py in [(z['x1']-clearance, z['y1']-clearance), (z['x1']-clearance, z['y2']+clearance),
                           (z['x2']+clearance, z['y1']-clearance), (z['x2']+clearance, z['y2']+clearance)]:
                px, py = max(0.0, min(100.0, px)), max(0.0, min(100.0, py))
                if not self._point_in_restricted(px, py):
                    nodes.append((px, py))
        # Deduplicate near-identical points.
        unique = []
        for p in nodes:
            if not any(dist(p, q) < 1e-7 for q in unique):
                unique.append(p)
        nodes = unique
        n = len(nodes)
        graph = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i+1, n):
                if not self._path_blocked_by_restricted(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1]):
                    w = dist(nodes[i], nodes[j])
                    graph[i].append((j, w)); graph[j].append((i, w))
        dists = [float('inf')] * n; prev = [-1] * n
        dists[0] = 0.0
        # Min-heap Dijkstra: O((n + edges) log n) vs the previous O(n²) linear-scan.
        # heap stores (dist, node); we discard stale entries by comparing against dists[u].
        heap = [(0.0, 0)]
        while heap:
            du, u = heapq.heappop(heap)
            if du > dists[u]:
                continue
            if u == 1:
                break
            for v, w in graph[u]:
                nd = du + w
                if nd < dists[v]:
                    dists[v] = nd; prev[v] = u
                    heapq.heappush(heap, (nd, v))
        if not math.isfinite(dists[1]):
            return None, []
        path_idx = []
        cur = 1
        while cur != -1:
            path_idx.append(cur)
            cur = prev[cur]
        path_idx.reverse()
        return dists[1], [nodes[i] for i in path_idx]

    def _restricted_blocked(self, crane: Crane, sx: float, sy: float) -> bool:
        path_dist, _ = self._shortest_accessible_path((crane.setup_x, crane.setup_y), (sx, sy))
        return path_dist is None

    def reset_layout(self, cranes: List[Dict], lifts: List[Dict], restricted_zones: Optional[List[Dict]] = None):
        """Reset environment from a user-edited site layout in 0-100 coordinates."""
        self.restricted_zones = self._normalize_restricted_zones(restricted_zones)
        self.nC = len(cranes)
        self.nL = len(lifts)
        self.hard_mask_total = 0
        self.executed_hard_total = 0
        self.restricted_mask_total = 0
        self.restricted_executed_total = 0
        self.step_count = 0
        self.events = []
        self._co_cache: Dict[Tuple, Dict] = {}
        self.cranes = []
        invalid_cranes = []
        for i, c in enumerate(cranes):
            x = float(c.get('x', c.get('setup_x', c.get('setupX', 8 + i*10))))
            y = float(c.get('y', c.get('setup_y', c.get('setupY', 8))))
            sx = float(c.get('setup_x', c.get('setupX', x)))
            sy = float(c.get('setup_y', c.get('setupY', y)))
            if self._point_in_restricted(sx, sy) or self._point_in_restricted(x, y):
                invalid_cranes.append(str(c.get('id', f'C{i+1}')))
            self.cranes.append(Crane(str(c.get('id', f'C{i+1}')), x, y, sx, sy, type=str(c.get('type', self.default_crane_type))))
        if invalid_cranes:
            raise ValueError('크레인 초기/setup 위치가 제한 구역 안에 있습니다: ' + ', '.join(invalid_cranes))
        self.lifts = []
        for i, l in enumerate(lifts):
            self.lifts.append(Lift(str(l.get('id', f'L{i+1}')), float(l.get('x', 20+i*5)), float(l.get('y', 40))))
        return self.observe()

    def run_policy_layout(self, policy: str, cranes: List[Dict], lifts: List[Dict], model=None, greedy=True, restricted_zones: Optional[List[Dict]] = None):
        self.reset_layout(cranes, lifts, restricted_zones)
        total_reward = 0.0
        while not self.is_done():
            obs, masks, glob = self.observe()
            if policy == 'random':
                actions=[self.rng.choice([i for i,m in enumerate(masks[ci]) if m] or [0]) for ci in range(self.nC)]
            elif policy in ('nearest','radiusPriority'):
                actions=[0 for _ in range(self.nC)]
            elif policy == 'mappo' and model is not None:
                actions=model.act_np(obs,masks,greedy=greedy)
            else:
                actions=[0 for _ in range(self.nC)]
            *_ , rewards, done, info = self.step(actions)
            total_reward += float(np.sum(rewards))
        s=self.summary(); s['reward']=total_reward
        return s

    def done_count(self):
        return sum(1 for l in self.lifts if l.done)

    def is_done(self):
        return self.done_count() >= self.nL or self.step_count >= self.max_steps

    def setup_target(self, crane: Crane, lift: Lift) -> Tuple[float, float, bool, bool, List[Tuple[float, float]], float]:
        cur = (crane.setup_x, crane.setup_y)
        lp = (lift.x, lift.y)
        candidates = []
        d = dist(cur, lp)
        if d <= self.crane_radius + 1e-9:
            candidates.append((crane.setup_x, crane.setup_y, True))
        if d > self.crane_radius + 1e-9:
            # Move along current-setup -> lift line, stopping crane_radius away from lift.
            ratio = (d - self.crane_radius) / max(d, 1e-9)
            nx = crane.setup_x + (lift.x - crane.setup_x) * ratio
            ny = crane.setup_y + (lift.y - crane.setup_y) * ratio
            candidates.append((nx, ny, False))
        # If the direct setup point/path is blocked, try setup points around the lift.
        # This allows lifts inside a restricted zone while keeping the crane outside.
        for k in range(16):
            ang = 2 * math.pi * k / 16.0
            sx = lift.x + math.cos(ang) * self.crane_radius
            sy = lift.y + math.sin(ang) * self.crane_radius
            if 0 <= sx <= 100 and 0 <= sy <= 100:
                candidates.append((sx, sy, False))
        best = None
        for sx, sy, same in candidates:
            actual = dist((sx, sy), lp)
            if actual > self.crane_radius + 1e-6:
                continue
            path_dist, path = self._shortest_accessible_path(cur, (sx, sy))
            if path_dist is None:
                continue
            direct_move = dist(cur, (sx, sy))
            score = (0 if same else 1, path_dist)
            if best is None or score < best[0]:
                best = (score, sx, sy, same, path, direct_move)
        if best is not None:
            _, sx, sy, same, path, direct_move = best
            return sx, sy, same, False, path, direct_move
        # Keep a deterministic fallback for diagnostics; caller will mask it.
        if candidates:
            sx, sy, same = candidates[0]
            return sx, sy, same, True, [], dist(cur, (sx, sy))
        return crane.setup_x, crane.setup_y, True, True, [], 0.0

    def candidate_outcome(self, ci: int, li: int) -> Dict:
        c, l = self.cranes[ci], self.lifts[li]
        # Cache key includes the crane state fields candidate_outcome actually reads,
        # so any mutation (mid-step assignment or reset) yields a fresh key and miss.
        key = (ci, c.available, c.setup_x, c.setup_y, li)
        cached = self._co_cache.get(key)
        if cached is not None:
            return cached
        sx, sy, same, restricted, move_path, direct_move = self.setup_target(c, l)
        path_move = sum(dist(move_path[i-1], move_path[i]) for i in range(1, len(move_path))) if move_path else direct_move
        move = path_move
        travel = move / 10.0
        setup = 0.0 if same else self.setup_time
        start = c.available
        finish = start + travel + setup + self.fixed_duration
        actual = dist((sx, sy), (l.x, l.y))
        result = dict(ci=ci, li=li, sx=sx, sy=sy, same=same, move=move, directMove=direct_move, detour=max(0.0, move-direct_move), movePath=move_path, travel=travel, setup=setup, start=start, finish=finish, actual=actual, restricted=restricted)
        self._co_cache[key] = result
        return result

    def _overlaps(self, a_start, a_finish, b_start, b_finish):
        return a_start < b_finish and b_start < a_finish

    def risk_counts(self, out: Dict, planned: Optional[List[Dict]] = None) -> Tuple[int, int]:
        hard = soft = 0
        planned = planned or []
        for e in self.events + planned:
            if not self._overlaps(out['start'], out['finish'], e['start'], e['finish']):
                continue
            cd = dist((out['sx'], out['sy']), (e['radiusCenterX'], e['radiusCenterY']))
            hard_lim = out['actual'] + e['actualLiftRadius']
            soft_lim = self.crane_radius + float(e.get('craneRadius', self.crane_radius))
            if cd < hard_lim - 1e-9:
                hard += 1
            elif cd < soft_lim - 1e-9:
                soft += 1
        return hard, soft

    def candidate_actions(self, ci: int, reserved: Optional[set] = None) -> List[Optional[int]]:
        reserved = reserved or set()
        avail = [i for i, l in enumerate(self.lifts) if not l.done and i not in reserved]
        if not avail:
            return [None] * self.K
        feasible=[]; blocked=[]
        for li in avail:
            out = self.candidate_outcome(ci, li)
            if out.get('restricted'):
                continue
            hard, soft = self.risk_counts(out)
            # Candidate-K composition: same-radius continuity, earliest finish, nearest/move, low risk.
            score = (0 if out['same'] else 1000) + out['finish'] + 0.18*out['move'] + 4*soft
            (blocked if hard>0 else feasible).append((score, li))
        scored = feasible if feasible else blocked
        scored.sort(key=lambda x: x[0])
        cands = [li for _, li in scored[:self.K]]
        return cands + [None] * (self.K - len(cands))

    def action_masks(self):
        masks=[]
        for ci in range(self.nC):
            cands=self.candidate_actions(ci)
            masks.append([li is not None for li in cands])
        return np.array(masks, dtype=np.bool_)

    # Per-candidate feature layout: 5 local + 12 candidate-specific = 17.
    _OBS_DIM = 17

    def _fill_candidate_features(self, ci: int, li: Optional[int], row: np.ndarray):
        """Write the 12 candidate-specific floats into `row[5:17]` (local prefix
        is filled by observe()). For li=None, leave zeros — matches the old
        `[0.0]*12` fallback. Replaces the previous list-allocating helper."""
        if li is None:
            return
        l = self.lifts[li]
        out = self.candidate_outcome(ci, li)
        hard, soft = self.risk_counts(out)
        rem = max(1, self.nL - self.done_count())
        nearby = sum(1 for x in self.lifts if not x.done and dist((x.x, x.y), (l.x, l.y)) <= self.crane_radius)
        row[5] = 1.0
        row[6] = 1.0 if out['same'] else 0.0
        row[7] = out['move'] / 100.0
        row[8] = out['travel'] / 20.0
        row[9] = out['setup'] / max(1.0, self.setup_time)
        row[10] = out['finish'] / 500.0
        row[11] = out['actual'] / max(1.0, self.crane_radius)
        row[12] = hard / 5.0
        row[13] = soft / 5.0
        row[14] = nearby / rem
        row[15] = l.x / 100.0
        row[16] = l.y / 100.0

    def observe(self):
        # Pre-allocate output arrays once per call rather than building nested Python
        # lists and calling np.array() on them. Saves the list→ndarray conversion
        # overhead (which dominated the tight train-loop path) and gives later code
        # a contiguous buffer to slice into.
        obs = np.zeros((self.nC, self.K, self._OBS_DIM), dtype=np.float32)
        masks = np.zeros((self.nC, self.K), dtype=np.bool_)
        done_frac = self.done_count() / max(1, self.nL)
        nL_norm = max(1, self.nL)
        for ci, c in enumerate(self.cranes):
            cands = self.candidate_actions(ci)
            # Local-features prefix is identical across all K candidates of this crane;
            # broadcast it into rows once instead of repeating per candidate.
            obs[ci, :, 0] = c.setup_x / 100.0
            obs[ci, :, 1] = c.setup_y / 100.0
            obs[ci, :, 2] = c.available / 500.0
            obs[ci, :, 3] = c.jobs / nL_norm
            obs[ci, :, 4] = done_frac
            for k, li in enumerate(cands):
                if li is not None:
                    masks[ci, k] = True
                    self._fill_candidate_features(ci, li, obs[ci, k])
        return obs, masks, self.global_state()

    def global_state(self):
        av=np.array([c.available for c in self.cranes], dtype=np.float32)
        return np.array([
            self.done_count()/max(1,self.nL),
            (self.nL-self.done_count())/max(1,self.nL),
            av.min()/500.0 if len(av) else 0,
            av.max()/500.0 if len(av) else 0,
            av.mean()/500.0 if len(av) else 0,
            av.std()/500.0 if len(av) else 0,
            self.nC/10.0,
            self.nL/100.0,
            self.K/12.0,
            self.step_count/max(1,self.max_steps),
            sum(e.get('softConflict',0) for e in self.events)/max(1,self.nL),
            sum(e.get('hardMask',0) for e in self.events)/max(1,self.nL),
            sum(e.get('move',0) for e in self.events)/1000.0,
            sum(e.get('setup',0) for e in self.events)/1000.0,
        ], dtype=np.float32)

    def step(self, actions: List[int]):
        self.step_count += 1
        rewards = np.zeros(self.nC, dtype=np.float32)
        planned=[]; used=set(); hard_masks=0; soft_total=0; restricted_masks=0
        order = sorted(range(self.nC), key=lambda i: self.cranes[i].available)
        # Bump the episode-cumulative restricted-mask counter once per restricted lift per
        # step. The previous version did this inside the crane loop, which counted each
        # lift up to nC times when the restriction was lift-position-driven (the common
        # case). Per-event/per-crane counts below are still tracked for visualization.
        for li0, l0 in enumerate(self.lifts):
            if l0.done:
                continue
            if all(self.candidate_outcome(ci, li0).get('restricted') for ci in order):
                self.restricted_mask_total += 1
        for ci in order:
            # Per-crane count for this step's events / per-step diagnostic.
            restricted_here = 0
            for li0, l0 in enumerate(self.lifts):
                if not l0.done and li0 not in used and self.candidate_outcome(ci, li0).get('restricted'):
                    restricted_here += 1
            restricted_masks += restricted_here
            cands = self.candidate_actions(ci, used)
            ai = int(actions[ci]) if ci < len(actions) else 0
            li = cands[ai] if 0 <= ai < len(cands) else None
            if li is None:
                if self.done_count() < self.nL:
                    rewards[ci] += self._coef(ci, 'p_idle')
                continue
            out = self.candidate_outcome(ci, li)
            hard, soft = self.risk_counts(out, planned)
            if hard > 0:  # hard overlap is infeasible; try the next feasible candidate before idling.
                hard_masks += hard
                self.hard_mask_total += hard
                replacement = None
                for alt_li in cands:
                    if alt_li is None or alt_li == li or alt_li in used:
                        continue
                    alt = self.candidate_outcome(ci, alt_li)
                    alt_hard, alt_soft = self.risk_counts(alt, planned)
                    if alt_hard == 0:
                        replacement = (alt_li, alt, alt_soft)
                        break
                if replacement is None:
                    rewards[ci] += self._coef(ci, 'p_idle')
                    continue
                li, out, soft = replacement
                hard = 0
            c, l = self.cranes[ci], self.lifts[li]
            event = {
                'craneId': c.id, 'craneIndex': ci, 'liftId': l.id, 'liftIndex': li,
                'start': out['start'], 'finish': out['finish'], 'travel': out['travel'], 'setup': out['setup'], 'duration': self.fixed_duration,
                'fromX': c.setup_x, 'fromY': c.setup_y, 'toX': out['sx'], 'toY': out['sy'],
                'radiusCenterX': out['sx'], 'radiusCenterY': out['sy'], 'liftX': l.x, 'liftY': l.y,
                'actualLiftRadius': out['actual'], 'craneRadius': self.crane_radius, 'dangerRadius': self.crane_radius,
                'sameRadius': out['same'], 'softConflict': soft, 'hardMask': hard, 'restrictedMask': restricted_here,
                'restrictedViolation': bool(out.get('restricted')), 'move': out['move'], 'directMove': out.get('directMove', out['move']),
                'restrictedDetourDistance': out.get('detour', 0.0),
                'movePath': [{'x': float(px), 'y': float(py)} for px, py in out.get('movePath', [])]
            }
            planned.append(event); used.add(li); soft_total += soft
            if out.get('restricted'):
                self.restricted_executed_total += 1
            task_time = out['finish'] - out['start']
            rewards[ci] += (self._coef(ci, 'r_single')
                            + (self._coef(ci, 'r_same') if out['same'] else 0.0)
                            + self._coef(ci, 'p_time') * task_time
                            + self._coef(ci, 'p_move') * out['move']
                            + self._coef(ci, 'p_inter_soft') * soft)
            c.setup_x, c.setup_y, c.available, c.jobs = out['sx'], out['sy'], out['finish'], c.jobs+1
            l.done, l.assigned = True, c.id
        self.events.extend(planned)
        done = self.is_done()
        if self.done_count() >= self.nL:
            denom = max(1, self.nC)
            for ci in range(self.nC):
                rewards[ci] += self._coef(ci, 'r_all') / denom
        obs, masks, glob = self.observe()
        info = self.summary()
        info['stepHardMask'] = hard_masks
        info['stepSoft'] = soft_total
        info['stepRestrictedMask'] = restricted_masks
        return obs, masks, glob, rewards, done, info

    def summary(self):
        makespan = max([c.available for c in self.cranes] + [0.0])
        return {
            'done': self.done_count(), 'total': self.nL, 'makespan': round(makespan, 3),
            'reward': 0.0, 'softInter': int(sum(e.get('softConflict',0) for e in self.events)),
            # NOTE: hardExecuted is structurally always 0 — step() forbids executing a hard-overlap
            # event by always trying a replacement or idling. Kept for schema compatibility with
            # the dashboard and downstream reporting tools. The 1000*hardExecuted term in
            # train.py / curriculum.py checkpoint_selection_score is therefore inactive.
            'hardExecuted': int(self.executed_hard_total),
            'hardMask': int(self.hard_mask_total),
            'hardInter': int(self.hard_mask_total),  # backward-compatible alias
            'restrictedMask': int(self.restricted_mask_total),
            'restrictedExecuted': int(self.restricted_executed_total),
            'restrictedZones': list(self.restricted_zones),
            'travelTotal': sum(e.get('travel',0.0) for e in self.events),
            'setupTotal': sum(e.get('setup',0.0) for e in self.events),
            'moveTotal': sum(e.get('move',0.0) for e in self.events),
            'restrictedDetourDistance': sum(e.get('restrictedDetourDistance',0.0) for e in self.events),
            'actualLiftRadiusAvg': float(np.mean([e['actualLiftRadius'] for e in self.events])) if self.events else 0.0,
            'softInterferenceRadiusAvg': float(np.mean([e.get('craneRadius', self.crane_radius) for e in self.events])) if self.events else 0.0,
            'actualDangerRadiusAvg': float(np.mean([e['dangerRadius'] for e in self.events])) if self.events else 0.0,
            'events': list(self.events),
            'cranes': [asdict(c) for c in self.cranes],
        }

    def run_policy(self, policy: str, model=None, seed: int = 0, greedy=True):
        self.reset(seed)
        total_reward=0.0
        while not self.is_done():
            obs,masks,glob = self.observe()
            if policy == 'random':
                actions=[self.rng.choice([i for i,m in enumerate(masks[ci]) if m] or [0]) for ci in range(self.nC)]
            elif policy in ('nearest','radiusPriority'):
                actions=[0 for _ in range(self.nC)]
            elif policy == 'mappo' and model is not None:
                actions=model.act_np(obs,masks,greedy=greedy)
            else:
                actions=[self.rng.choice([i for i,m in enumerate(masks[ci]) if m] or [0]) for ci in range(self.nC)]
            *_ , rewards, done, info = self.step(actions)
            total_reward += float(np.sum(rewards))
        s=self.summary(); s['reward']=total_reward
        return s
