from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.audio.decoder import resolve_ffmpeg_executable

CURATED_8_STYLES = [
    {
        "style_id": "01_pop_ballad_clean",
        "style_name_zh": "华语流行 / 抒情清音",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1v43b6qEQ9/",
            "https://www.bilibili.com/video/BV1AA41187Gu/",
            "https://www.bilibili.com/video/BV1f8411f7xy/",
        ],
    },
    {
        "style_id": "02_jrock_anime",
        "style_name_zh": "日系摇滚 / 二次元摇滚",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1YT411C7ik/",
            "https://www.bilibili.com/video/BV1JR4y1D7wy/",
        ],
    },
    {
        "style_id": "03_classic_rock_solo",
        "style_name_zh": "经典摇滚 / 歌唱感 Solo",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1zP411S74e/",
            "https://www.bilibili.com/video/BV1FE421T7Pf/",
            "https://www.bilibili.com/video/BV1Jg4y1579x/",
        ],
    },
    {
        "style_id": "04_funk_citypop",
        "style_name_zh": "Funk / City Pop 律动",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1At421a7ZY/",
            "https://www.bilibili.com/video/BV1S24y1y7u5/",
            "https://www.bilibili.com/video/BV1eV4y1C7Yf/",
        ],
    },
    {
        "style_id": "05_blues_neosoul",
        "style_name_zh": "布鲁斯 / Neo-Soul",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1SR4y1Z7Zi/",
            "https://www.bilibili.com/video/BV1nSLQ6REQ9/",
            "https://www.bilibili.com/video/BV1qz421i7yM/",
        ],
    },
    {
        "style_id": "06_classic_rock_punk",
        "style_name_zh": "经典英伦摇滚 / 流行朋克",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1Zx4y1b7q4/",
            "https://www.bilibili.com/video/BV1ty411q7yi/",
            "https://www.bilibili.com/video/BV1Ri4y1S7QH/",
        ],
    },
    {
        "style_id": "07_modern_metal",
        "style_name_zh": "现代金属 / 硬摇滚",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1JBrgBaEEE/",
            "https://www.bilibili.com/video/BV1p4411n7sd/",
            "https://www.bilibili.com/video/BV1kL41167Fx/",
        ],
    },
    {
        "style_id": "08_ambient_postrock",
        "style_name_zh": "氛围 / 后摇 / Shoegaze",
        "target_new": 2,
        "urls": [
            "https://www.bilibili.com/video/BV1w1wczbEGz/",
            "https://www.bilibili.com/video/BV1cckcYnExd/",
            "https://www.bilibili.com/video/BV1x6bLzGEU2/",
        ],
    },
]


def _download_single(url: str, out_dir: Path, prefix: str, ffmpeg_path: str) -> Path | None:
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    bvid = url.rstrip("/").split("/")[-1]
    existing = list(out_dir.glob(f"*{bvid}*.mp4"))
    if existing:
        print(f"    [cached] {existing[0].name}")
        return existing[0]

    ydl_opts = {
        "outtmpl": str(out_dir / f"{prefix}_%(id)s_%(title).45s.%(ext)s"),
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg_path,
        "windowsfilenames": True,
        "noplaylist": True,
        "socket_timeout": 15,
        "retries": 2,
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            fname = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
            if fname.exists():
                return fname
            found = list(out_dir.glob(f"*{bvid}*.mp4"))
            return found[0] if found else None
    except Exception as exc:
        print(f"    [error] {url}: {exc}")
        return None


def main() -> None:
    base_dir = PROJECT_ROOT / "test" / "eight_styles"
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "manifest.json"
    ffmpeg_path = resolve_ffmpeg_executable()

    manifest: List[Dict[str, Any]] = []

    preseeded = [
        (
            "01_pop_ballad_clean",
            "华语流行 / 抒情清音",
            PROJECT_ROOT / "test" / "BV1rdPJznExJ" / "20_21. 櫂 - ヨルシカ.mp4",
            "BV1rdPJznExJ_p20",
        ),
        (
            "02_jrock_anime",
            "日系摇滚 / 二次元摇滚",
            PROJECT_ROOT / "test" / "BV1u14y1p7qz_希区柯克  Yorushika - Hitchcock 电吉他TAB谱.mp4",
            "BV1u14y1p7qz",
        ),
        (
            "02_jrock_anime",
            "日系摇滚 / 二次元摇滚",
            PROJECT_ROOT / "test" / "BV1X24y1t7oQ_【TAB】[Alexandros]  閃光　白井さんパート【电吉他】【弾いてみた】.mp4",
            "BV1X24y1t7oQ",
        ),
    ]
    for sid, sname, p, bvid in preseeded:
        if p.exists():
            manifest.append(
                {
                    "style_id": sid,
                    "style_name_zh": sname,
                    "bvid": bvid,
                    "title": p.stem,
                    "path": str(p.resolve()),
                    "preseeded": True,
                }
            )

    for style in CURATED_8_STYLES:
        sid = style["style_id"]
        sname = style["style_name_zh"]
        target = int(style["target_new"])
        style_dir = base_dir / sid
        print(f"\n=== [{sid}] {sname} ===")
        got = 0
        for url in style["urls"]:
            if got >= target:
                break
            bvid = url.rstrip("/").split("/")[-1]
            prefix = f"{sid[:2]}_{got + 1:02d}"
            print(f"  -> Downloading {bvid} ...")
            saved = _download_single(url, style_dir, prefix, ffmpeg_path)
            if saved and saved.exists():
                got += 1
                manifest.append(
                    {
                        "style_id": sid,
                        "style_name_zh": sname,
                        "bvid": bvid,
                        "title": saved.stem,
                        "url": url,
                        "path": str(saved.resolve()),
                        "preseeded": False,
                    }
                )
                print(f"     [OK] {saved.name} ({saved.stat().st_size / (1024*1024):.1f} MB)")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n>>> Finished! Total 8-style TAB dataset tracks: {len(manifest)}")
    print(f">>> Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
