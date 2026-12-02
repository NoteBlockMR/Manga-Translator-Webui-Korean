@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\package_source.py
) else (
    py -3.12 scripts\package_source.py
)
set "PACKAGE_EXIT=%ERRORLEVEL%"
if "%PACKAGE_EXIT%"=="0" (
    echo Source ZIP created in the dist folder.
) else (
    echo [ERROR] Source packaging failed.
)
pause
exit /b %PACKAGE_EXIT%
