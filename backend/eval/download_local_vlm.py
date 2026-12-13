from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
BASE_URL = f"https://modelscope.cn/models/{MODEL_ID}/resolve/master"
TARGET_DIR = Path(r"f:\guitar\backend\data\models\Qwen2.5-VL-3B-Instruct")

CONFIG_FILES = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "chat_template.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
]


def download_file(session: requests.Session, filename: str, dest: Path) -> None:
    url = f"{BASE_URL}/{filename}"
    part = dest.with_suffix(dest.suffix + ".part")

    # Quick resume check
    resume_pos = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={resume_pos}-"} if resume_pos > 0 else {}

    with session.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
        if r.status_code == 416 and part.exists():
            part.rename(dest)
            return
        r.raise_for_status()
        is_partial = r.status_code == 206
        content_len = int(r.headers.get("content-length", 0))
        total = resume_pos + content_len if is_partial else content_len

        if dest.exists() and total > 0 and dest.stat().st_size == total:
            print(f"  [cached] {filename} ({total / 1024**2:.1f} MB)", flush=True)
            return

        mode = "ab" if is_partial else "wb"
        written = resume_pos if is_partial else 0
        t0 = time.perf_counter()
        last_log = t0

        with part.open(mode) as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                written += len(chunk)
                now = time.perf_counter()
                if total > 50 * 1024 * 1024 and (now - last_log) >= 5.0:
                    mb_s = (written - (resume_pos if is_partial else 0)) / max(now - t0, 0.1) / 1024**2
                    pct = (written / total * 100.0) if total > 0 else 0.0
                    print(
                        f"  [downloading] {filename}: {written/1024**2:.0f}/{total/1024**2:.0f} MB ({pct:.1f}%, {mb_s:.1f} MB/s)",
                        flush=True,
                    )
                    last_log = now

    if dest.exists():
        dest.unlink()
    part.rename(dest)
    dt = max(time.perf_counter() - t0, 0.01)
    print(f"  [done] {filename}: {dest.stat().st_size / 1024**2:.1f} MB in {dt:.1f}s", flush=True)


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    # Bypass local proxy for direct China ModelScope CDN speed!
    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": "ToneCraft-Downloader/1.0"})

    print(f">>> Downloading {MODEL_ID} via ModelScope direct CDN -> {TARGET_DIR}", flush=True)
    for fn in CONFIG_FILES:
        download_file(session, fn, TARGET_DIR / fn)

    idx_data = json.loads((TARGET_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(idx_data["weight_map"].values()))
    print(f">>> Downloading {len(shards)} weight shards: {shards}", flush=True)
    for sh in shards:
        download_file(session, sh, TARGET_DIR / sh)

    total_gb = sum(f.stat().st_size for f in TARGET_DIR.glob("*") if f.is_file()) / 1024**3
    print(f">>> ALL MODEL FILES READY! Total size on F: = {total_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
