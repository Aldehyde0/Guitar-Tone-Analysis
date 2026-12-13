from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DI_DIR = ASSETS_DIR / "di"
IR_DIR = ASSETS_DIR / "irs"


def _fetch_json(url: str, timeout: int = 12):
    req = urllib.request.Request(url, headers={"User-Agent": "ToneCraft-Eval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, dest: Path, timeout: int = 25) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [cached] {dest.name} ({dest.stat().st_size // 1024} KB)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ToneCraft-Eval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 1000:
            return False
        dest.write_bytes(data)
        print(f"  [downloaded] {dest.name} ({len(data) // 1024} KB)")
        return True
    except Exception as exc:
        print(f"  [skip] {url} -> {exc}")
        return False


def main() -> None:
    DI_DIR.mkdir(parents=True, exist_ok=True)
    IR_DIR.mkdir(parents=True, exist_ok=True)

    print(">>> 1. Fetching real Fender Telecaster clean DI & real hardware Ibanez TS9 WAVs (GuitarML/PedalNetRT)...")
    di_candidates = [
        (
            "https://raw.githubusercontent.com/GuitarML/PedalNetRT/master/data/ts9_test1_in_FP32.wav",
            DI_DIR / "telecaster_clean_di.wav",
        ),
        (
            "https://raw.githubusercontent.com/GuitarML/PedalNetRT/master/data/ts9_test1_out_FP32.wav",
            DI_DIR / "telecaster_real_ts9_out.wav",
        ),
        (
            "https://raw.githubusercontent.com/GuitarML/GuitarLSTM/main/data/ts9_test1_in_FP32.wav",
            DI_DIR / "telecaster_clean_di.wav",
        ),
        (
            "https://raw.githubusercontent.com/GuitarML/GuitarLSTM/main/data/ts9_test1_out_FP32.wav",
            DI_DIR / "telecaster_real_ts9_out.wav",
        ),
    ]
    for url, dest in di_candidates:
        if not dest.exists():
            _download(url, dest)

    print("\n>>> 2. Discovering & downloading real Guitar Speaker Cabinet IR .wav files...")
    ir_repos = [
        "https://api.github.com/repos/orodamaral/Speaker-Cabinets-IRs/git/trees/main?recursive=1",
        "https://api.github.com/repos/orodamaral/Speaker-Cabinets-IRs/git/trees/master?recursive=1",
        "https://api.github.com/repos/neural-amp-modeler-wasm/neural-amp-modeler-wasm/git/trees/main?recursive=1",
    ]
    downloaded_irs = 0
    for api_url in ir_repos:
        if downloaded_irs >= 4:
            break
        try:
            tree = _fetch_json(api_url)
            branch = "main" if "/main?" in api_url else "master"
            repo = api_url.split("/repos/")[1].split("/git/")[0]
            wavs = [
                item["path"]
                for item in tree.get("tree", [])
                if item.get("path", "").lower().endswith(".wav")
            ]
            # Pick diverse speaker IRs (Fender/Marshall/Mesa/Vox/4x12/2x12)
            preferred_keywords = ["marshall", "fender", "mesa", "v30", "4x12", "2x12", "greenback", "vox", "cab"]
            scored = sorted(
                wavs,
                key=lambda p: (
                    -sum(1 for kw in preferred_keywords if kw in p.lower()),
                    len(p),
                ),
            )
            for rel_path in scored[:5]:
                if downloaded_irs >= 4:
                    break
                raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/" + urllib.request.quote(rel_path)
                safe_name = Path(rel_path).name.replace(" ", "_")
                if _download(raw_url, IR_DIR / safe_name):
                    downloaded_irs += 1
        except Exception as exc:
            print(f"  [repo skip] {api_url} -> {exc}")

    print("\n>>> Summary of local real assets:")
    print("  DI files:", [p.name for p in sorted(DI_DIR.glob("*.wav"))])
    print("  IR files:", [p.name for p in sorted(IR_DIR.glob("*.wav"))])


if __name__ == "__main__":
    main()
