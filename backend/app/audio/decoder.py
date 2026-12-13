from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path


def resolve_ffmpeg_executable() -> str:
    """Resolve system FFmpeg or fall back to imageio-ffmpeg bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "未找到 FFmpeg。请安装系统 FFmpeg 或确保虚拟环境中已安装 imageio-ffmpeg。"
        ) from exc


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def decode_to_wav(
    input_path: Path,
    output_wav_path: Path,
    sample_rate: int = 44100,
    channels: int = 2,
) -> Path:
    """Extract and normalize audio from MP3/MP4/WAV/FLAC/M4A into standard PCM WAV."""
    if not input_path.exists():
        raise FileNotFoundError(f"输入音频/视频文件不存在: {input_path}")

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_ffmpeg_executable()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg 解码失败 ({input_path.name}):\n{result.stderr[-800:]}"
        )

    return output_wav_path
