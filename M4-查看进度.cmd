@echo off
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m4-status
if not defined NUTRI_NO_PAUSE pause
