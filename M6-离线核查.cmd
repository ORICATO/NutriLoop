@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
echo 正在复算 9 组同种子对照、商品配对区间和推理时延。
python -X utf8 -B "scripts\audit_m6.py"
if errorlevel 1 (
  echo 核对未通过。请检查文件是否完整解压，并确认本机可运行 Python 3。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
echo 离线核查通过，未启动模型。现场推理请使用开发机上的“重放历史模型”。
if not defined NUTRI_NO_BROWSER start "" "%~dp0evidence\m6\index.html"
if not defined NUTRI_NO_PAUSE pause
exit /b 0
