@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
python -X utf8 -B scripts\m8_check.py
if errorlevel 1 (
  echo 请核对 Python 安装、解压目录和上方具体错误。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not defined NUTRI_NO_PAUSE pause
exit /b 0
