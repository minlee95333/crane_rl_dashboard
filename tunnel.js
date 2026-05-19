const localtunnel = require('localtunnel');
(async () => {
  try {
    const tunnel = await localtunnel({ port: 8000 });
    console.log('PUBLIC_URL=' + tunnel.url);
    const heartbeat = setInterval(() => console.log('heartbeat ' + new Date().toISOString()), 30000);
    tunnel.on('close', () => {
      clearInterval(heartbeat);
      console.log('TUNNEL_CLOSED');
      process.exit(0);
    });
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
})();
