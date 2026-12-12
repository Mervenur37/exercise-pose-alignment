@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Once kurulum.bat dosyasini calistirin.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import flask" 2>nul || ".venv\Scripts\python.exe" -m pip install flask
echo Arayuz aciliyor... Tarayici kendiliginden acilacak (http://127.0.0.1:5050)
echo Kapatmak icin bu pencereyi kapatin.
echo.
".venv\Scripts\python.exe" sunucu.py
pause
