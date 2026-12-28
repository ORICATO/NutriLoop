@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
python -X utf8 -B scripts\m9_check.py
if errorlevel 1 (
  echo 请核对本项目 evidence\m9 目录和上方提示。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not defined NUTRI_NO_PAUSE pause
exit /b 0
