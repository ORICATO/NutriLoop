@echo off
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
echo NutriLoop · R3 反馈组 · 种子 17 · 固定验证集
echo 正在核对历史模型和代码，在独立目录重放 30 张验证图。请等待全部完成。
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m4-replay 3 B 17
set "NUTRI_RESULT=%ERRORLEVEL%"
if not "%NUTRI_RESULT%"=="0" echo 未通过重放核查。请检查上方提示，确认第三轮已完成且训练和识别均已释放显卡。
if not defined NUTRI_NO_PAUSE pause
exit /b %NUTRI_RESULT%
