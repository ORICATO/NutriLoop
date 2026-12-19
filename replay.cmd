@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
if not exist "DELIVERY.json" (
  echo 请在完整解压后的 NutriLoop 课程交付目录内执行，本入口不操作开发数据。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
set "WSLENV=%WSLENV%:NUTRI_M7_PORT:NUTRI_M7_BASE:NUTRI_M7_VAULT:UV_OFFLINE"
echo 仅接受已封存的模型和授权评估资料。若未接入资料，请改用 verify.cmd 离线复算。
set "choice="
if /i "%~1"=="cpu" set "choice=M-CPU-w16"
if /i "%~1"=="gpu" set "choice=M0-s17"
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/python3.12 -X utf8 -E -s -B -m scripts.m7_launch replay %choice%
if errorlevel 1 (
  echo 操作未完成。请查看上方提示和 README.md，不要改动封存文件。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not defined NUTRI_NO_PAUSE pause
exit /b 0
