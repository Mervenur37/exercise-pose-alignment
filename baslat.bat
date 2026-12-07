@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Once kurulum.bat dosyasini calistirin.
  pause
  exit /b 1
)
echo Arayuz aciliyor... Tarayici kendiliginden acilacak (http://127.0.0.1:7860)
echo Kapatmak icin bu pencereyi kapatin.
echo.
".venv\Scripts\python.exe" app.py --open
pause
