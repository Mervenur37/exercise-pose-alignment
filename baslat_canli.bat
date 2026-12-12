@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Once kurulum.bat dosyasini calistirin.
  pause
  exit /b 1
)
echo ==================================================
echo   Canli Mod
echo ==================================================
echo  Referans video secin:
echo    1 - Durus egzersizleri (53 sn, onerilen)
echo    2 - Sabah sporu (80 sn)
echo.
set /p SECIM=Seciminiz (1/2, Enter = 1): 
set REF=videos\durus_referans_1dk.mp4
if "%SECIM%"=="2" set REF=videos\referans_video_kisa.mp4
echo.
echo Kamera aciliyor... Tam ekranda SPACE ile baslar, ESC ile cikar.
".venv\Scripts\python.exe" canli.py --ref "%REF%"
pause
