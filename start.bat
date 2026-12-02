@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment was not found.
    echo Run setup.bat before starting this application.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" launcher.py
if errorlevel 1 (
    echo.
    echo [ERROR] Application startup failed. See the error message above.
    pause
    exit /b 1
)
endlocal
