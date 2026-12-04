@echo off
rem One-click setup: create venv and install dependencies (run once, 5-15 min)
rem NOTE: keep this file ASCII-only. Chinese instructions are in "使用说明.txt" / see README.
cd /d "%~dp0"
title Sentiment Analysis System - Setup

echo [1/4] Checking Python ...
where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] Python not found.
    echo Please install Python 3.10 - 3.13 first, and CHECK "Add Python to PATH"
    echo Download: https://www.python.org/downloads/windows/
    echo Then run this script again.
    echo.
    pause
    exit /b 1
)
python --version

echo.
echo [2/4] Creating virtual environment .venv ...
if exist .venv\Scripts\python.exe (
    echo venv already exists, skip
) else (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv. Check your Python version is 3.10 - 3.13
        pause
        exit /b 1
    )
)

echo.
echo [3/4] Installing dependencies, about 400MB, 5-15 min ...
.venv\Scripts\python.exe -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python.exe -m pip install -r requirements_runtime.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo [ERROR] Dependency install failed. Check your network and run this script again.
    pause
    exit /b 1
)

echo.
echo [4/4] Setup done! Starting the app ...
call run.bat
