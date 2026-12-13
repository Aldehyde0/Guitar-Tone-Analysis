# 一键启动 ToneCraft 本地开发环境（FastAPI 后端 + React 前端）
$ErrorActionPreference = "Stop"

Write-Host ">>> 启动 ToneCraft FastAPI 音频引擎 (http://127.0.0.1:8765) ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "f:\guitar\backend\.venv\Scripts\python.exe" `
    -ArgumentList "f:\guitar\backend\run_server.py" `
    -WorkingDirectory "f:\guitar\backend" `
    -PassThru

Start-Sleep -Seconds 2

Write-Host ">>> 启动 React + Vite 工作台 (http://127.0.0.1:5173) ..." -ForegroundColor Green
try {
    Set-Location "f:\guitar\frontend"
    npm run dev
} finally {
    if ($backend -and !$backend.HasExited) {
        Write-Host ">>> 正在关闭后端服务..." -ForegroundColor Yellow
        Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    }
}
