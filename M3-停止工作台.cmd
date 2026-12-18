@echo off
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh workbench --stop
if errorlevel 1 (
  echo 请核实当前工作台与端口状态。
  pause
  exit /b 1
)
echo 本项目工作台已停止。
