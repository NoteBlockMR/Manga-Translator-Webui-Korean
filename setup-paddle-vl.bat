@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv-ocr\Scripts\python.exe" (
  echo Run setup-ocr.bat first to prepare the isolated OCR environment.
  pause
  exit /b 1
)
".venv-ocr\Scripts\python.exe" -X utf8 scripts\setup_paddle_vl.py
if errorlevel 1 (
  echo Model preparation failed. Check the messages above.
  pause
  exit /b 1
)
echo Ready. Restart start.bat and refresh the browser with Ctrl+F5.
pause
