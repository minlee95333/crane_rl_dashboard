@echo off
setlocal EnableExtensions
chcp 65001 >nul

REM ============================================================
REM Crane RL Dashboard one-click launcher (Windows, native Python)
REM Double-click this Start.bat to:
REM   1) start the Python server in a new console window
REM   2) wait until the server is ready
REM   3) open the dashboard in your default browser
REM ============================================================

set "PORT=8000"
REM Use 127.0.0.1 (IPv4 loopback) instead of "localhost" because this machine's
REM hosts file has the localhost entries commented out, so Windows falls back to
REM DNS for "localhost" and each request takes ~5s — long enough to break the
REM readiness probe even though app.py is actually running fine.
set "HOST=127.0.0.1"
set "URL=http://%HOST%:%PORT%"
set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "READY_URL=%URL%/api/config"
set "PYTHON_EXE=C:\Users\wf\AppData\Local\Python\bin\python.exe"

if not exist "%PYTHON_EXE%" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3 or fix PYTHON_EXE in this script.
    pause
    exit /b 1
  )
  set "PYTHON_EXE=python"
)

echo.
echo ================================================
echo   Crane RL Dashboard Launcher
echo ================================================
echo [INFO] Dashboard URL: %URL%
echo [INFO] Project dir:   %PROJECT_DIR%
echo [INFO] Python:        %PYTHON_EXE%
echo.

REM ------------------------------------------------------------
REM 1) If the server is already running, do not start a duplicate.
REM ------------------------------------------------------------
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$url='%READY_URL%'; $ok=$false; for($i=1; $i -le 3; $i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 3; if($r.StatusCode -eq 200){ $ok=$true; break } } catch { Start-Sleep -Milliseconds 500 } }; if($ok){ exit 0 } else { exit 1 }" >nul 2>nul

if %ERRORLEVEL% EQU 0 (
  echo [INFO] Server is already running.
) else (
  echo [INFO] Starting server in a new window...
  echo [INFO] Keep the server window open while using the dashboard.
  echo.

  REM Use `start /D "<dir>"` to set the new window's working directory rather than
  REM embedding `cd /d "..."` in the inner command. This avoids nested-quote parsing
  REM around the Korean Desktop path ("바탕 화면" contains a space).
  start "Crane RL Dashboard Server" /D "%PROJECT_DIR%" cmd /k "chcp 65001 >nul && set PORT=%PORT% && "%PYTHON_EXE%" app.py"

  echo [INFO] Waiting for server readiness...
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$url='%READY_URL%'; $ok=$false; for($i=1; $i -le 60; $i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 3; if($r.StatusCode -eq 200){ $ok=$true; break } } catch { Start-Sleep -Milliseconds 1000 } }; if($ok){ exit 0 } else { exit 1 }"

  if errorlevel 1 (
    echo.
    echo [ERROR] Server did not become ready within 60 seconds.
    echo [ERROR] Please check the "Crane RL Dashboard Server" window for errors.
    pause
    exit /b 1
  )
)

echo [INFO] Opening dashboard in your default browser...
start "" "%URL%"

echo.
echo [OK] Server and dashboard are ready.
echo [OK] Browser URL: %URL%
echo.
echo To stop the server:
echo   1. Go to the "Crane RL Dashboard Server" window
echo   2. Press Ctrl+C, or close that window
echo.
pause
