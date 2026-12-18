@echo off
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
if not exist "outputs\desk\index.html" (
  echo 正在构建本机页面
  call npm.cmd run build
  if errorlevel 1 (
    echo 构建失败，请检查本机 Node.js 和项目依赖。
    pause
    exit /b 1
  )
)
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $url='http://127.0.0.1:8811/'; function Test-NutriDesk { try { $r=Invoke-RestMethod -Uri ($url+'api/status') -TimeoutSec 2; return ($r.deployment_id -match '^(R0-[0-9]+-|D-)' -and $r.demos.Count -gt 0) } catch { return $false } }; if(-not (Test-NutriDesk)){ $d=New-Item -ItemType Directory -Force -Path 'outputs\m3'; $log=Join-Path $d.FullName ('local-'+(Get-Date -Format yyyyMMdd-HHmmss)); $p=Start-Process -FilePath 'wsl.exe' -ArgumentList '-d Ubuntu-24.04 --exec bash scripts/lab.sh workbench' -WorkingDirectory (Get-Location).Path -PassThru -WindowStyle Hidden -RedirectStandardOutput ($log+'.log') -RedirectStandardError ($log+'.err'); Write-Output '正在连接本机标注平台和识别服务，请稍候。'; for($i=0;$i -lt 130;$i++){ if(Test-NutriDesk){break}; if($p.HasExited){Get-Content -LiteralPath ($log+'.err') -Tail 8; exit 1}; Start-Sleep -Seconds 1 } }; if(-not (Test-NutriDesk)){Write-Output '本机服务未就绪，请检查端口和启动日志。'; exit 1}; if($env:NUTRI_NO_BROWSER -ne '1'){Start-Process $url}"
if errorlevel 1 pause
