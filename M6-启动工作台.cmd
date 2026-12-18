@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
set "M6_HIDE_BROWSER=%NUTRI_NO_BROWSER%"
set "NUTRI_NO_BROWSER=1"
python -X utf8 -B scripts\m6_ui_check.py
if errorlevel 1 (
  echo 正在更新进化账本前端。
  call npm.cmd run build
  if errorlevel 1 exit /b 1
  python -X utf8 -B scripts\m6_ui_check.py
  if errorlevel 1 exit /b 1
)
call "%~dp0M5-启动工作台.cmd"
if errorlevel 1 exit /b 1
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $s=Invoke-RestMethod -Uri 'http://127.0.0.1:8811/api/status' -TimeoutSec 8; if(-not $s.ledger_available){exit 1};Write-Output ('NutriLoop  '+$s.deployment_id+'  '+$s.device)"
if errorlevel 1 (
  echo 账本未加载。请核对 evidence\m6，并用本阶段脚本重新启动。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
if not "%M6_HIDE_BROWSER%"=="1" start "" "http://127.0.0.1:8811/?tab=ledger"
exit /b 0
