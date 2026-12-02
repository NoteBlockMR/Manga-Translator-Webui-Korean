@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHON_COMMAND=py"
set "PYTHON_ARGUMENT=-3.12"
py -3.12 -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
if not errorlevel 1 goto install
set "PYTHON_COMMAND=%LocalAppData%\Programs\Python\Python312\python.exe"
set "PYTHON_ARGUMENT="
if exist "%PYTHON_COMMAND%" goto install
set "PYTHON_COMMAND=python"
python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
if not errorlevel 1 goto install
echo.
echo [ERROR] 64-bit Python 3.12 was not found.
echo Install Python 3.12 from https://www.python.org/downloads/windows/
echo Include Tcl/Tk and select "Add Python to PATH", then run this file again.
pause
exit /b 1
:install
"%PYTHON_COMMAND%" %PYTHON_ARGUMENT% scripts\setup_amd.py %*
set "SETUP_EXIT=%ERRORLEVEL%"
echo.
if "%SETUP_EXIT%"=="0" (
    echo Setup completed. Use start.bat to launch Manga Translator.
) else (
    echo Setup did not complete. Review the error above and run setup.bat again.
)
pause
exit /b %SETUP_EXIT%
