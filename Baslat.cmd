@echo off
setlocal
set "PROJECT_DIR=%~dp0"
if not exist "%PROJECT_DIR%scripts\run_app.py" set "PROJECT_DIR=%USERPROFILE%\Desktop\AI-Fitness-Coach\"
if not exist "%PROJECT_DIR%scripts\run_app.py" if defined OneDrive set "PROJECT_DIR=%OneDrive%\Desktop\AI-Fitness-Coach\"
if not exist "%PROJECT_DIR%scripts\run_app.py" (
    echo Proje klasoru bulunamadi. Bu dosyayi AI-Fitness-Coach klasorunden acin.
    pause
    exit /b 1
)
if not exist "%PROJECT_DIR%.venv\Scripts\python.exe" (
    echo Proje Python ortami bulunamadi:
    echo %PROJECT_DIR%.venv\Scripts\python.exe
    echo Proje klasorundeki kurulum adimlari tamamlanmali.
    pause
    exit /b 1
)
pushd "%PROJECT_DIR%"
if errorlevel 1 exit /b 1
echo AI Fitness Coach baslatiliyor...
"%PROJECT_DIR%.venv\Scripts\python.exe" "%PROJECT_DIR%scripts\run_app.py" %*
set "APP_EXIT=%ERRORLEVEL%"
popd
if not "%APP_EXIT%"=="0" pause
exit /b %APP_EXIT%
