@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
echo NutriLoop M8 · 启动分时标注
wsl.exe -d Ubuntu-24.04 --exec bash scripts/m8.sh study start
if errorlevel 1 (
  echo 操作未完成，请检查上方提示。不会停止其他工作台。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not defined NUTRI_NO_BROWSER start "" "http://127.0.0.1:8864/"
exit /b 0
