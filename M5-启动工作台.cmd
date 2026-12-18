@echo off
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
call "%~dp0M3-启动工作台.cmd"
if errorlevel 1 exit /b 1
