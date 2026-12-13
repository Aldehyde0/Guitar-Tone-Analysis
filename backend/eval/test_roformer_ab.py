from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.audio.separator import separate_guitar_stem


def _chorus_metrics(wav_path: Path, t0: float, t1: float) -> dict:
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(y, axis=1)
    seg = mono[int(t0 * sr) : int(t1 * sr)]
    rms_frames = librosa.feature.rms(y=seg, frame_length=2048, hop_length=512)[0]
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9))
    active = float(np.mean(rms_frames > 0.015))
    # Stereo side energy ratio (rhythm electric guitars in choruses are often wide L/R panned, while vocals are center!)
    seg_st = y[int(t0 * sr) : int(t1 * sr)]
    side_rms = float(np.sqrt(np.mean((seg_st[:, 0] - seg_st[:, 1]) ** 2)))
    mid_rms = float(np.sqrt(np.mean((seg_st[:, 0] + seg_st[:, 1]) ** 2)) + 1e-9)
    return {
        "chorus_rms_db": round(rms_db, 2),
        "chorus_active_ratio": round(active, 3),
        "stereo_side_ratio": round(side_rms / mid_rms, 3),
    }


def main() -> None:
    # Use a chorus-heavy vocal + electric guitar song from existing library: 星座になれたら
    song_dir = Path(
        r"f:\guitar\backend\data\outputs\eight_styles\02_jrock_anime\02_01_BV1YT411C7ik_【TAB譜】星座になれたら（若能化作星座） 結束バンド（孤独摇滚） 电吉他 含solo"
    )
    analysis = json.loads((song_dir / "analysis_result.json").read_text(encoding="utf-8"))
    old_guitar = Path(analysis["guitar_stem_path"])
    decoded_wav = old_guitar.parent / "decoded.wav"
    assert decoded_wav.exists(), f"Missing {decoded_wav}"

    # Slice a 32-second excerpt covering pre-chorus -> full high-energy vocal+guitar chorus (52s - 84s)
    scratch_root = Path(
        r"C:\Users\Aldehyde\.gemini\antigravity\brain\c5df7f29-375e-464e-b02a-c811a328a261\scratch\sep_ab_test"
    )
    scratch_root.mkdir(parents=True, exist_ok=True)
    y_full, sr = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
    excerpt_wav = scratch_root / "chorus_excerpt_32s.wav"
    sf.write(str(excerpt_wav), y_full[int(52 * sr) : int(84 * sr)], sr, subtype="PCM_16")
    print(f"Prepared 32s vocal+guitar chorus excerpt from {song_dir.name} (52s-84s)")

    results = {}
    for mode in ("htdemucs_6s", "bs_roformer_sw", "roformer_cascade"):
        out_cache = scratch_root / f"run_{mode}"
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        sep_out = separate_guitar_stem(
            excerpt_wav,
            cache_dir=out_cache,
            separation_mode=mode,
            force=True,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        post_vram = round(torch.cuda.memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        # Measure the peak chorus window (10s - 24s inside the 32s clip = 62s - 76s of song)
        m = _chorus_metrics(sep_out.guitar_wav, 10.0, 24.0)
        # Save short 10s audition clip (12s - 22s) for direct listening check
        g_arr, g_sr = sf.read(str(sep_out.guitar_wav), dtype="float32", always_2d=True)
        sf.write(str(scratch_root / f"listen_{mode}_10s.wav"), g_arr[int(12 * g_sr) : int(22 * g_sr)], g_sr, subtype="PCM_16")
        results[mode] = {
            "elapsed_sec_32s": elapsed,
            "peak_vram_mb": peak_vram,
            "post_unload_vram_mb": post_vram,
            **m,
        }
        print(f"  [{mode:17s}] time={elapsed:5.2f}s | peak_vram={peak_vram:6.1f} MB | post_vram={post_vram:4.1f} MB | {m}")

    print("\n=== Summary JSON ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
