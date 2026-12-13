@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

echo ================================================================
echo   ToneCraft AI 扩展一键安装脚本 (BS-RoFormer 6轨 / Qwen2.5-VL)
echo ================================================================
echo.

set "ROOT_DIR=%~dp0"
set "BACKEND_DIR=%ROOT_DIR%backend"
set "VENV_DIR=%BACKEND_DIR%\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_PIP=%VENV_DIR%\Scripts\pip.exe"

if not exist "%BACKEND_DIR%\requirements-lite.txt" (
    echo [错误] 未找到 backend\requirements-lite.txt，请在仓库根目录运行此脚本。
    pause
    exit /b 1
)

echo 请选择需要安装的 AI 扩展模块：
echo   [1] BS-RoFormer 高精 6 轨分轨 (推荐，约需 1.3 GB 模型 + PyTorch)
echo   [2] 本地视觉大模型 Qwen2.5-VL-3B 谱面转 .gp5 (建议 RTX 6GB+ 显存)
echo   [3] 全部安装 (1 + 2 完整离线高精版)
echo   [0] 退出
echo.
set /p "CHOICE=请输入数字 [1/2/3/0]: "
if "%CHOICE%"=="0" exit /b 0
if not "%CHOICE%"=="1" if not "%CHOICE%"=="2" if not "%CHOICE%"=="3" (
    echo [错误] 无效选项：%CHOICE%
    pause
    exit /b 1
)

echo.
set /p "USE_MIRROR=是否使用国内 HuggingFace 镜像 (hf-mirror.com) 加速下载？[Y/n]: "
if /i not "%USE_MIRROR%"=="n" (
    set "HF_ENDPOINT=https://hf-mirror.com"
    echo [信息] 已启用镜像加速: %HF_ENDPOINT%
)

:: 1. 检查或创建 Python 虚拟环境
if not exist "%VENV_PY%" (
    echo.
    echo [1/4] 未检测到 backend\.venv，正在创建轻量虚拟环境...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败，请先安装 Python 3.10+ 并加入 PATH。
        pause
        exit /b 1
    )
    echo [1/4] 正在先安装基础依赖 requirements-lite.txt ...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PIP%" install -r "%BACKEND_DIR%\requirements-lite.txt"
    if errorlevel 1 (
        echo [错误] 安装基础依赖失败。
        pause
        exit /b 1
    )
)

:: 2. 检测 NVIDIA GPU 并安装 PyTorch
echo.
echo [2/4] 检测 PyTorch 与显卡环境...
"%VENV_PY%" -c "import torch; print('PyTorch 已安装:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>nul
if errorlevel 1 (
    nvidia-smi >nul 2>&1
    if not errorlevel 1 (
        echo [信息] 检测到 NVIDIA GPU，正在安装 PyTorch CUDA 12.4 版本...
        "%VENV_PIP%" install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    ) else (
        echo [信息] 未检测到 NVIDIA GPU，正在安装 PyTorch CPU 版本...
        "%VENV_PIP%" install torch torchaudio
    )
    if errorlevel 1 (
        echo [错误] PyTorch 安装失败，请检查网络连接。
        pause
        exit /b 1
    )
)

:: 3. 安装 AI 扩展 Python 包
echo.
echo [3/4] 正在安装 AI 扩展依赖...
if "%CHOICE%"=="1" (
    "%VENV_PIP%" install "audio-separator>=0.40.0" "onnxruntime>=1.19.0" "audioread>=3.0.1" "demucs>=4.0.1"
) else if "%CHOICE%"=="2" (
    "%VENV_PIP%" install "transformers>=4.49.0" "accelerate>=1.2.0" "bitsandbytes>=0.45.0" "qwen-vl-utils>=0.0.8" "huggingface_hub>=0.27.0"
) else (
    "%VENV_PIP%" install -r "%BACKEND_DIR%\requirements-ai.txt" "huggingface_hub>=0.27.0"
)
if errorlevel 1 (
    echo [错误] 扩展依赖安装失败。
    pause
    exit /b 1
)

:: 确保 ffmpeg.exe 位于 .venv\Scripts 方便 audio-separator 调用
if not exist "%VENV_DIR%\Scripts\ffmpeg.exe" (
    "%VENV_PY%" -c "import imageio_ffmpeg, shutil, pathlib; src=imageio_ffmpeg.get_ffmpeg_exe(); dst=pathlib.Path(r'%VENV_DIR%\Scripts\ffmpeg.exe'); shutil.copy2(src, dst); print('已就绪:', dst)"
)

:: 4. 下载离线模型权重到 backend\data\models\
echo.
echo [4/4] 正在下载对应的离线模型权重（支持断点续传）...

if "%CHOICE%"=="1" goto :DOWNLOAD_ROFORMER
if "%CHOICE%"=="3" goto :DOWNLOAD_ROFORMER
goto :CHECK_VLM

:DOWNLOAD_ROFORMER
echo.
echo [下载] BS-RoFormer 两阶段级联 6 轨分轨权重 (~1.28 GB)...
"%VENV_PY%" -c "from pathlib import Path; from audio_separator.separator import Separator; d=Path(r'%BACKEND_DIR%\data\models\audio_separator'); d.mkdir(parents=True, exist_ok=True); s=Separator(model_file_dir=str(d), output_dir=str(d)); s.load_model('model_bs_roformer_ep_317_sdr_12.9755.ckpt'); s.load_model('BS-Roformer-SW.ckpt'); print('BS-RoFormer 权重下载完成！')"
if errorlevel 1 (
    echo [警告] BS-RoFormer 模型下载中断，可重新运行本脚本续传。
)

:CHECK_VLM
if "%CHOICE%"=="2" goto :DOWNLOAD_VLM
if "%CHOICE%"=="3" goto :DOWNLOAD_VLM
goto :DONE

:DOWNLOAD_VLM
echo.
echo [下载] Qwen/Qwen2.5-VL-3B-Instruct 离线视觉识谱模型...
"%VENV_PY%" -c "from pathlib import Path; from huggingface_hub import snapshot_download; d=Path(r'%BACKEND_DIR%\data\models\Qwen2.5-VL-3B-Instruct'); d.mkdir(parents=True, exist_ok=True); snapshot_download(repo_id='Qwen/Qwen2.5-VL-3B-Instruct', local_dir=str(d), local_dir_use_symlinks=False); print('Qwen2.5-VL-3B-Instruct 下载完成！')"
if errorlevel 1 (
    echo [警告] Qwen2.5-VL 模型下载中断，可重新运行本脚本续传。
)

:DONE
echo.
echo ================================================================
echo   安装流程完成！重新启动 ToneCraft 即可使用高精 AI 扩展功能。
echo ================================================================
pause
exit /b 0
