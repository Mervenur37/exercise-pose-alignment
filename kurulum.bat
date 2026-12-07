@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================
echo   Hareket Hizalama - Kurulum (sadece bir kere)
echo ==================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [HATA] Python bulunamadi. https://www.python.org adresinden Python 3.12 kurun
  echo        ve kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
  pause
  exit /b 1
)

echo [1/3] Sanal ortam olusturuluyor (.venv)...
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 (
    echo [HATA] Sanal ortam olusturulamadi.
    pause
    exit /b 1
  )
)

echo.
echo [2/3] Paketler kuruluyor (ilk seferde 3-5 dakika surebilir)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [HATA] Paket kurulumu basarisiz oldu. Internet baglantinizi kontrol edip tekrar deneyin.
  pause
  exit /b 1
)

echo.
echo [3/3] MediaPipe poz modeli indiriliyor...
if not exist "models" mkdir models
if not exist "models\pose_landmarker_full.task" (
  curl -L -o "models\pose_landmarker_full.task" "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
) else (
  echo Model zaten var.
)
if not exist "models\pose_landmarker_full.task" (
  echo [HATA] Model indirilemedi.
  pause
  exit /b 1
)

echo.
echo ==================================================
echo   Kurulum tamamlandi!  Arayuz icin baslat.bat'a cift tiklayin.
echo ==================================================
pause
