@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "SETUP_ERROR="
if not exist ".venv\Scripts\python.exe" set "SETUP_ERROR=Python virtual environment .venv is missing."
if not exist "webui\node_modules\.bin\vite.cmd" set "SETUP_ERROR=Frontend dependencies are missing."
where npm.cmd >nul 2>&1 || set "SETUP_ERROR=Node.js npm.cmd is not on PATH."
if not exist ".env" (
    if not defined APP_PASSWORD set "SETUP_ERROR=Create .env or set APP_PASSWORD and APP_TOKEN."
    if not defined APP_TOKEN set "SETUP_ERROR=Create .env or set APP_PASSWORD and APP_TOKEN."
)
if defined SETUP_ERROR goto setup_required

start "Image Labeling API - port 8000" "%ComSpec%" /d /k ".venv\Scripts\python.exe -m uvicorn server.app.main:app --host 127.0.0.1 --port 8000" || goto launch_failed
start "Image Labeling Web" "%ComSpec%" /d /k "npm.cmd --prefix webui run dev" || goto launch_failed
popd
exit /b 0

:setup_required
echo %SETUP_ERROR%
echo Follow the first-time setup in README.md.
popd
pause
exit /b 1

:launch_failed
echo A service window could not be opened. Check any service window already opened.
popd
pause
exit /b 1
