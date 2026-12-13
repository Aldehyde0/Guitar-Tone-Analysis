from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import analyze_song
from app.schemas.tone import GearProfile
from app.tone_db.synthetic_bank import SyntheticToneBank
from app.visualization.diagnostic_plot import save_diagnostic_plot

DATA_DIR = Path(r"f:\guitar\backend\data")
EIGHT_STYLES_DIR = DATA_DIR / "outputs" / "eight_styles"

# 7 flagship TAB songs across 5 major guitar styles (total ~11 min audio -> ~3.5 min on RTX 4060!)
FLAGSHIP_KEYS = [
    ("01_pop_ballad_clean", "01_01_BV1v43b6qEQ9", "bs_roformer_sw"),
    ("01_pop_ballad_clean", "01_02_BV1AA41187Gu", "bs_roformer_sw"),
    ("02_jrock_anime", "02_01_BV1YT411C7ik", "roformer_cascade"),  # already cached 6-stem cascade!
    ("03_classic_rock_solo", "03_01_BV1zP411S74e", "bs_roformer_sw"),
    ("03_classic_rock_solo", "03_02_BV1FE421T7Pf", "bs_roformer_sw"),
    ("04_funk_citypop", "04_01_BV1At421a7ZY", "bs_roformer_sw"),
    ("07_modern_metal", "07_01_BV1JBrgBaEEE", "bs_roformer_sw"),
]


def main() -> None:
    t_all = time.perf_counter()

    # 1. Build BS-RoFormer-SW calibrated tone bank fingerprints
    print("=== Step 1: Building BS-RoFormer-SW calibrated ToneBank fingerprints ===")
    t0 = time.perf_counter()
    bank_path = DATA_DIR / "tone_bank" / "synthetic_bank_roformer_v2.json"
    bank = SyntheticToneBank(
        cache_path=bank_path,
        demucs_calibrate=True,
        calibration_mode="bs_roformer_sw",
    )
    print(f"  [OK] Calibrated {len(bank.fingerprints)} archetypes in {time.perf_counter()-t0:.1f}s -> {bank_path.name}")

    # 2. Batch-upgrade 7 flagship TAB songs to full 6-stem BS-RoFormer & re-analyze with new RoFormer fingerprints
    print("\n=== Step 2: Upgrading 7 Flagship TAB Songs to 6-Stem BS-RoFormer ===")
    upgraded = 0
    for style_dir_name, key_prefix, sep_mode in FLAGSHIP_KEYS:
        style_dir = EIGHT_STYLES_DIR / style_dir_name
        matches = [d for d in style_dir.iterdir() if d.is_dir() and d.name.startswith(key_prefix)]
        if not matches:
            print(f"  [SKIP] Not found: {style_dir_name}/{key_prefix}")
            continue
        out_dir = matches[0]
        analysis_path = out_dir / "analysis_result.json"
        if not analysis_path.exists():
            continue
        raw_old = json.loads(analysis_path.read_text(encoding="utf-8"))
        src_file = Path(raw_old["source_file"])
        if not src_file.exists():
            print(f"  [SKIP] Source missing: {src_file}")
            continue

        gear = GearProfile(**raw_old["gear_profile"])
        t_song = time.perf_counter()
        print(f"  [RUN] {out_dir.name[:55]} ({sep_mode}) ...")
        result, diag = analyze_song(
            input_path=src_file,
            gear_profile=gear,
            data_dir=DATA_DIR,
            skip_separation=False,
            force_separate=False,  # reuses cache ONLY if cached mode == sep_mode; otherwise runs BS-RoFormer!
            separation_mode=sep_mode,
        )
        updated_dict = result.model_dump()
        for k in ("genre_style_id", "genre_style_name"):
            if k in raw_old:
                updated_dict[k] = raw_old[k]
        analysis_path.write_text(json.dumps(updated_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        save_diagnostic_plot(result, diag, out_dir / "diagnostic_plot.png")
        stems_dir = DATA_DIR / "cache" / result.file_hash / "stems"
        n_stems = len(list(stems_dir.glob("*.wav"))) if stems_dir.exists() else 0
        print(
            f"    [OK] {time.perf_counter()-t_song:.1f}s | {n_stems} stems | "
            f"{len(result.segments)} segs | top={result.segments[0].matched_anchor_name if result.segments else '-'}"
        )
        upgraded += 1

    print(f"\n=== Phase 3 Batch Complete: {upgraded} flagship songs upgraded in {time.perf_counter()-t_all:.1f}s ===")


if __name__ == "__main__":
    main()
