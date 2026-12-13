from __future__ import annotations

import gc
import os
import sys
import time
import tracemalloc
from pathlib import Path

import psutil

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi.testclient import TestClient

from app.audio.previewer import TonePreviewRequest, render_preview_wav_bytes
from app.pipeline import analyze_song
from app.schemas.tone import GearProfile
from app.server import app
from app.visualization.diagnostic_plot import save_diagnostic_plot


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_memory_and_perf_audit() -> dict:
    client = TestClient(app)
    proc = psutil.Process(os.getpid())

    # Warmup one call so lazy imports/caches settle before measuring leak slope
    lib = client.get("/api/library").json()
    first_id = lib["analyzed"][0]["result_id"]
    _ = client.get(f"/api/results/{first_id}")
    _ = render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", amp_gain=6.0))
    gc.collect()

    tracemalloc.start()
    rss_start = _rss_mb()
    snap_start = tracemalloc.take_snapshot()
    print(f"Baseline RSS after warmup: {rss_start:.1f} MB")

    # 1. API endpoint soak test (40x library + 30x result + 30x retranslate + 15x real DSP tone preview)
    t0 = time.perf_counter()
    for i in range(40):
        r = client.get("/api/library")
        assert r.status_code == 200
    t_lib = (time.perf_counter() - t0) / 40 * 1000

    t0 = time.perf_counter()
    for i in range(30):
        r = client.get(f"/api/results/{first_id}")
        assert r.status_code == 200
    t_res = (time.perf_counter() - t0) / 30 * 1000

    t0 = time.perf_counter()
    for i in range(25):
        cfg = "SSS" if i % 2 == 0 else "HSS"
        r = client.post(
            f"/api/results/{first_id}/retranslate",
            json={"guitar_pickup_config": cfg, "gear_type": "entry_multi_fx", "gear_model_hint": "NUX MG-300"},
        )
        assert r.status_code == 200
    t_ret = (time.perf_counter() - t0) / 25 * 1000

    t0 = time.perf_counter()
    for i in range(15):
        r = client.post(
            "/api/preview/tone",
            json={
                "riff_style": "rock_riff" if i % 2 == 0 else "arpeggio_and_chords",
                "amp_gain": 3.0 + (i % 6),
                "bass": 5.0,
                "mid": 5.5,
                "treble": 6.0,
                "reverb_enabled": True,
                "reverb_mix": 3.0,
            },
        )
        assert r.status_code == 200 and len(r.content) > 100000
    t_prev = (time.perf_counter() - t0) / 15 * 1000

    gc.collect()
    rss_after_api = _rss_mb()
    snap_after_api = tracemalloc.take_snapshot()
    api_py_delta_mb = sum(s.size_diff for s in snap_after_api.compare_to(snap_start, "lineno")) / (1024 * 1024)

    # 2. Repeated full audio DSP analysis + matplotlib diagnostic plot render (1 warmup + 3 measured cycles)
    manifest = PROJECT_ROOT / "test" / "eight_styles" / "manifest.json"
    items = __import__("json").loads(manifest.read_text(encoding="utf-8"))
    sample_mp4 = Path(items[0]["path"])
    gear = GearProfile(guitar_pickup_config="HSS", gear_type="entry_multi_fx", gear_model_hint="NUX MG-300")
    tmp_png = BACKEND_ROOT / "data" / "outputs" / "_memtest_diag.png"

    # Cycle 0 warmup loads lazy libraries (librosa, numba, matplotlib, sklearn) once
    res0, diag0 = analyze_song(sample_mp4, gear, BACKEND_ROOT / "data", skip_separation=False)
    save_diagnostic_plot(res0, diag0, tmp_png)
    del res0, diag0
    gc.collect()
    snap_cycle_base = tracemalloc.take_snapshot()
    rss_cycles = [round(_rss_mb(), 1)]

    for c in range(3):
        res, diag = analyze_song(sample_mp4, gear, BACKEND_ROOT / "data", skip_separation=False)
        save_diagnostic_plot(res, diag, tmp_png)
        del res, diag
        gc.collect()
        rss_cycles.append(round(_rss_mb(), 1))
    tmp_png.unlink(missing_ok=True)

    gc.collect()
    rss_end = _rss_mb()
    snap_end = tracemalloc.take_snapshot()
    tracemalloc.stop()

    cycle_diff_stats = snap_end.compare_to(snap_cycle_base, "lineno")
    cycle_py_delta_mb = sum(s.size_diff for s in cycle_diff_stats) / (1024 * 1024)
    top_allocs = [str(s) for s in cycle_diff_stats[:3]]
    rss_growth_api_mb = rss_after_api - rss_start
    rss_growth_cycles_mb = rss_cycles[-1] - rss_cycles[0]

    # Check GPU VRAM cleanly released
    vram_mb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            vram_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
    except Exception:
        pass

    report = {
        "rss_start_mb": round(rss_start, 1),
        "rss_after_api_soak_mb": round(rss_after_api, 1),
        "rss_api_delta_mb": round(rss_growth_api_mb, 1),
        "tracemalloc_api_soak_delta_mb": round(api_py_delta_mb, 3),
        "rss_analysis_cycles_mb": rss_cycles,
        "rss_cycle_drift_mb": round(rss_growth_cycles_mb, 1),
        "tracemalloc_cycles_delta_mb": round(cycle_py_delta_mb, 3),
        "top_cycle_allocs": top_allocs,
        "rss_end_mb": round(rss_end, 1),
        "gpu_vram_after_mb": vram_mb,
        "latency_ms": {
            "library_avg": round(t_lib, 1),
            "result_avg": round(t_res, 1),
            "retranslate_avg": round(t_ret, 1),
            "tone_preview_avg": round(t_prev, 1),
        },
        "open_fds_or_handles": proc.num_handles() if hasattr(proc, "num_handles") else None,
    }
    print("\n=== MEMORY & PERFORMANCE AUDIT REPORT ===")
    print(__import__("json").dumps(report, indent=2, ensure_ascii=False))

    # Strict zero-leak assertions across BOTH API soak and repeated DSP+matplotlib cycles
    assert rss_growth_api_mb < 25.0, f"API soak RSS grew too much: {rss_growth_api_mb:.1f} MB"
    assert abs(api_py_delta_mb) < 5.0, f"API soak Python heap grew too much: {api_py_delta_mb:.3f} MB"
    assert rss_growth_cycles_mb < 15.0, f"Repeated analysis+plot cycle RSS drifted: {rss_growth_cycles_mb:.1f} MB"
    assert abs(cycle_py_delta_mb) < 5.0, f"Repeated analysis+plot Python heap leaked: {cycle_py_delta_mb:.3f} MB"
    assert vram_mb < 50.0, f"CUDA VRAM not released after jobs: {vram_mb:.1f} MB"
    print(">>> MEMORY LEAK & PERFORMANCE AUDIT PASSED!")
    return report


if __name__ == "__main__":
    run_memory_and_perf_audit()
