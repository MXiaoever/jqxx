@echo off
rem Start the app: opens browser at http://localhost:8501 (run install.bat first, once)
cd /d "%~dp0"
title Sentiment Analysis System - Demo

if not exist .venv\Scripts\python.exe (
    echo Environment not installed yet. Please run install.bat first.
    pause
    exit /b 1
)

echo ==================================================
echo   Starting... browser will open at:
echo   http://localhost:8501
echo   Close this window to stop the server.
echo ==================================================
rem Redirect user profile into the project so Streamlit can write its .streamlit data
if not exist ".home" mkdir ".home"
if not exist ".home\mpl" mkdir ".home\mpl"
if not exist ".home\tmp" mkdir ".home\tmp"
set "USERPROFILE=%~dp0.home"
set "HOME=%~dp0.home"
set "MPLCONFIGDIR=%~dp0.home\mpl"
set "TEMP=%~dp0.home\tmp"
set "TMP=%~dp0.home\tmp"
.venv\Scripts\python.exe -m streamlit run app\app.py --server.headless true
pause
