@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
if not exist "DELIVERY.json" (
  echo 请在完整解压后的 NutriLoop 课程交付目录内执行。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
set "WSLENV=%WSLENV%:NUTRI_M7_PORT:NUTRI_M7_BASE:UV_OFFLINE"
echo 仅复训 R0-17 的检测和识别模型，使用独立目录和 NVIDIA 显卡。请先停止本版工作台。
echo 不加载验证或测试图。已完成的副本只重新核对参数。中途退出后可从最近断点继续。
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/python3.12 -X utf8 -E -s -B -m scripts.m7_launch retrain
if errorlevel 1 (
  echo 未完成。请查看上方提示和 README.md，保留已有的训练记录。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not defined NUTRI_NO_PAUSE pause
exit /b 0
