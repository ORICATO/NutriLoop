@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
echo 正在核对部署历史、两次测量顺序、逐图计时和隔离训练记录。
python -X utf8 -B "scripts\audit_m5.py"
if errorlevel 1 (
  echo 检查未通过。请确认安装 Python 3 并完整解压文件，再查看上方错误信息。
  if not defined NUTRI_NO_PAUSE pause
  exit /b 1
)
echo 核查通过。结果来自 30 款验证商品，此入口不会运行模型或读取测试图。
if not defined NUTRI_NO_BROWSER start "" "%~dp0evidence\m5\index.html"
if not defined NUTRI_NO_PAUSE pause
exit /b 0
