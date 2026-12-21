@echo off
chcp 65001 >nul
setlocal
set "PY=D:\venvs\oct-app\Scripts\python.exe"
if not exist "%PY%" (
  echo Chua co moi truong cai dat. Xem README.md, muc "Cai dat".
  pause
  exit /b 1
)
set "GRADIO_ANALYTICS_ENABLED=False"
set "PYTHONUTF8=1"
echo Dang mo ung dung... Giu cua so nay mo trong luc su dung; dong cua so de tat ung dung.
set "FLAG=--mo-trinh-duyet"
if defined OCT_APP_NO_BROWSER set "FLAG="
"%PY%" "%~dp0app.py" %FLAG%
if errorlevel 1 pause
