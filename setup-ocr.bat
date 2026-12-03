@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Run setup.bat first to create the virtual environment.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt -c constraints.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -X utf8 scripts\setup_ocr.py --gpu
if errorlevel 1 goto failed
echo PP-OCRv6 is ready. Restart start.bat and refresh the browser with Ctrl+F5.
pause
exit /b 0
:failed
echo [ERROR] OCR setup failed. Review the message above.
pause
exit /b 1
