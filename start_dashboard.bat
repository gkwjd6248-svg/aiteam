@echo off
setlocal

cd /d "%~dp0"

echo Starting Hackathon Dashboard...
echo Project: %CD%
echo URL: http://127.0.0.1:8501
echo.

if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
    "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m streamlit.web.cli run app.py --global.developmentMode false --server.headless true --server.port 8501 --browser.gatherUsageStats false
) else (
    python -m streamlit.web.cli run app.py --global.developmentMode false --server.headless true --server.port 8501 --browser.gatherUsageStats false
)

echo.
echo Dashboard stopped. Press any key to close this window.
pause >nul
