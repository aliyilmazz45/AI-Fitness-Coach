@echo off
chcp 65001 >nul
cd /d "%~dp0"
title AI Fitness Coach - Tanima ve Sayac Egitimi
if /I "%~1"=="--check" goto check
echo AI FITNESS COACH - OTOMATIK TANIMA VE SAYAC
echo 13 hareket. Form modeli egitilmez. Kamera kaydi alinmaz.
echo Bu pencereyi kapatmayin; bilgisayari acik ve prize takili tutun.
echo Sonuclar ve hatalar results\recognition_counter altina kaydedilir.
"%~dp0.venv\Scripts\python.exe" -u -X utf8 scripts\resume_recognition_counter.py --run
set "FITNESS_EXIT=%ERRORLEVEL%"
echo.
echo Islem donus kodu: %FITNESS_EXIT%
if "%FITNESS_EXIT%"=="0" echo Egitim, degerlendirme ve gorsel rapor tamamlandi. Sonuclari_Ac.cmd dosyasini acin.
if not "%FITNESS_EXIT%"=="0" echo Islem durdu. results\recognition_counter\latest.json dosyasina bakin.
pause
exit /b %FITNESS_EXIT%
:check
"%~dp0.venv\Scripts\python.exe" -X utf8 scripts\resume_recognition_counter.py
