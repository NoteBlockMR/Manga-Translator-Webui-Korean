@echo off
setlocal
cd /d "%~dp0"
where ollama >nul 2>&1
if errorlevel 1 (
  echo Ollama was not found. Run setup-ollama.bat first.
  pause
  exit /b 1
)
echo Downloading Qwen3-VL 4B Instruct Q4 for local vision assistance...
ollama pull qwen3-vl:4b-instruct-q4_K_M
if errorlevel 1 (
  echo Download failed. Check Ollama and your network.
  pause
  exit /b 1
)
echo Ready. Restart the app and enable Qwen vision assistance in analysis options.
pause
