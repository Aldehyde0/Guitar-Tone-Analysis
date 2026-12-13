from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.audio.decoder import resolve_ffmpeg_executable


def download_videos(urls: list[str], out_dir: Path, cookies_from_browser: str | None = None) -> None:
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_path = resolve_ffmpeg_executable()

    ydl_opts = {
        "outtmpl": str(out_dir / "%(id)s_%(title).60s.%(ext)s"),
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg_path,
        "restrictfilenames": False,
        "windowsfilenames": True,
        "noplaylist": True,
        "socket_timeout": 10,
        "retries": 2,
    }
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for url in urls:
            # Strip noisy tracking query parameters
            clean_url = url.split("?")[0]
            print(f"\n>>> Downloading: {clean_url}")
            ydl.download([clean_url])


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 B 站视频并合并为标准 MP4（供音色/谱面测试）")
    parser.add_argument("urls", nargs="+", help="一个或多个 B 站视频链接或 BV 号")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "test",
        help="输出目录（默认: f:\\guitar\\test）",
    )
    parser.add_argument(
        "--cookies-from-browser",
        type=str,
        default=None,
        help="可选：从本地浏览器读取登录态以获取 1080P 高清画质（如 edge / chrome）",
    )
    args = parser.parse_args()
    normalized = [
        u if u.startswith("http") else f"https://www.bilibili.com/video/{u}/"
        for u in args.urls
    ]
    download_videos(normalized, args.out_dir, args.cookies_from_browser)


if __name__ == "__main__":
    main()
