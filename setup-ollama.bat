@echo off
setlocal
cd /d "%~dp0"
set "OLLAMA_COMMAND=ollama"
where ollama >nul 2>&1
if not errorlevel 1 goto choose
set "OLLAMA_COMMAND=%LocalAppData%\Programs\Ollama\ollama.exe"
if exist "%OLLAMA_COMMAND%" goto choose
echo [ERROR] Ollama was not found.
echo Install and start Ollama from https://ollama.com/download/windows
pause
exit /b 1
:choose
echo Start Ollama before downloading a model.
echo 1. Hy-MT2 7B - higher quality, more memory
echo 2. Hy-MT2 1.8B - smaller download, lower memory use
choice /c 12 /n /m "Select a model [1/2]: "
if errorlevel 2 goto small
"%OLLAMA_COMMAND%" pull hf.co/tencent/Hy-MT2-7B-GGUF:Q4_K_M
goto done
:small
"%OLLAMA_COMMAND%" pull hf.co/tencent/Hy-MT2-1.8B-GGUF:Q4_K_M
:done
set "MODEL_EXIT=%ERRORLEVEL%"
if not "%MODEL_EXIT%"=="0" echo [ERROR] Model download failed. Check that Ollama is running.
pause
exit /b %MODEL_EXIT%
