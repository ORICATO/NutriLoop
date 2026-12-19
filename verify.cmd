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
echo 正在核对文件、封存信息和 9 组配对。此操作不执行推理。
rem Select a working interpreter first. A failed verification never gets retried on another runtime.
py -3.12 -I -B -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
if errorlevel 1 goto system_python
py -3.12 -X utf8 -E -s -B -m scripts.m7_check
set "checkexit=%errorlevel%"
goto result
:system_python
python.exe -I -B -c "import sys; sys.exit(sys.version_info[:2] < (3,12))" >nul 2>&1
if errorlevel 1 goto linux_python
python.exe -X utf8 -E -s -B -m scripts.m7_check
set "checkexit=%errorlevel%"
goto result
:linux_python
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/python3.12 -X utf8 -E -s -B -m scripts.m7_check
set "checkexit=%errorlevel%"
:result
if not "%checkexit%"=="0" (
  echo 操作未完成。请查看上方提示和 README.md，不要改动封存文件。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not defined NUTRI_NO_PAUSE pause
exit /b 0
