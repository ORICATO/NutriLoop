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
set "mode=auto"
if /i "%~1"=="cpu" set "mode=cpu"
if /i "%~1"=="gpu" set "mode=gpu"
echo NutriLoop 正在核对完整提交包并启动独立工作台。首次依赖安装可能需要联网。
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/python3.12 -X utf8 -E -s -B -m scripts.m7_launch start %mode%
if errorlevel 1 (
  echo 操作未完成。请查看上方提示和 README.md，不要改动封存文件。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
set "url=http://127.0.0.1:8841/"
if "%NUTRI_M7_PORT%"=="8851" set "url=http://127.0.0.1:8851/"
if not defined NUTRI_NO_BROWSER start "" "%url%"
exit /b 0
