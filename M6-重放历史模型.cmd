@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
echo NutriLoop  M6  /  R0 种子 17  /  锁定评估重放
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m6-demo
if errorlevel 1 (
  echo 这次没有取得一致的重放凭据。请检查当前是否有其他任务占用设备，并核对版本及本机运行环境。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not defined NUTRI_NO_PAUSE pause
exit /b 0
