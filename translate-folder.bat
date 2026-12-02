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
set "MANGA_SOURCE=%~dp0mangalist"
set "MANGA_OUTPUT=%~dp0results\mangalist"
if not "%~1"=="" (
    set "MANGA_SOURCE=%~f1"
    set "MANGA_OUTPUT=%~dp0results\%~nx1"
)
echo.
echo Source: "%MANGA_SOURCE%"
echo Output: "%MANGA_OUTPUT%"
echo Start Ollama before running this script. Source files will not be modified.
echo Run this file again to resume an interrupted job.
echo.
".venv\Scripts\python.exe" -u scripts\translate_folder.py "%MANGA_SOURCE%" --output "%MANGA_OUTPUT%"
set "MANGA_EXIT=%ERRORLEVEL%"
echo.
if "%MANGA_EXIT%"=="0" (
    echo Translation completed successfully.
    start "" "%MANGA_OUTPUT%"
) else (
    echo Some tasks could not be completed.
    echo Check the error above and summary.json in the output folder.
)
pause
exit /b %MANGA_EXIT%
