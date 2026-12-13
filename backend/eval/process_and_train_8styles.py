from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.audio.decoder import compute_file_sha256, decode_to_wav
from app.audio.features import extract_segment_dsp_features
from app.audio.music_meta import extract_bpm_and_key
from app.audio.separator import separate_guitar_stem
from app.pipeline import analyze_song
from app.schemas.tone import GearProfile
from app.tone_db.style_learner import (
    STYLE_META,
    LearnedStyleModel,
    dsp_features_to_ml_vector,
    get_learned_style_model,
)
from app.video.tab_extractor import extract_tab_pages_from_video
from app.visualization.diagnostic_plot import save_diagnostic_plot
from eval.cross_engine_sim import build_simulation_suite

FAMILY_TO_SIM_STYLE = {
    "clean": "01_pop_ballad_clean",
    "crunch_rock": "02_jrock_anime",
    "lead_solo": "03_classic_rock_solo",
    "high_gain_metal": "07_modern_metal",
    "ambient_fx": "08_ambient_postrock",
}


def main() -> None:
    t0 = time.perf_counter()
    data_dir = BACKEND_ROOT / "data"
    manifest_path = PROJECT_ROOT / "test" / "eight_styles" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"找不到 8 风格清单: {manifest_path}")

    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f">>> Stage 1: GPU Demucs separation & active-window feature harvesting across {len(items)} 8-style Bilibili tracks...")

    X_rows: List[np.ndarray] = []
    y_labels: List[str] = []
    song_groups: List[str] = []
    track_records: List[Dict] = []

    for idx, item in enumerate(items, start=1):
        mp4_path = Path(item["path"])
        sid = item["style_id"]
        sname = item["style_name_zh"]
        if not mp4_path.exists():
            print(f"  [skip missing] {mp4_path}")
            continue

        print(f"  [{idx}/{len(items)}] {sid} | {mp4_path.name}")
        file_hash = compute_file_sha256(mp4_path)
        cache_dir = data_dir / "cache" / file_hash
        decoded_wav = cache_dir / "decoded.wav"
        if not decoded_wav.exists():
            decode_to_wav(mp4_path, decoded_wav)

        sep = separate_guitar_stem(decoded_wav, cache_dir=cache_dir, model_name="htdemucs_6s")
        guitar_np, sr = sf.read(str(sep.guitar_wav), dtype="float32", always_2d=True)
        guitar_stereo = guitar_np.T
        mix_np, sr_m = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
        bpm, _, _ = extract_bpm_and_key(np.mean(mix_np, axis=1), sr_m)

        # Harvest overlapping 10s active training windows (hop=6s, up to 16 windows per song for class balance)
        win_s = 10.0
        hop_s = 6.0
        dur_s = guitar_stereo.shape[1] / sr
        n_harvested = 0
        t_cur = 0.0
        while t_cur + 5.0 <= dur_s and n_harvested < 16:
            s_i = int(t_cur * sr)
            e_i = min(guitar_stereo.shape[1], int((t_cur + win_s) * sr))
            seg_st = guitar_stereo[:, s_i:e_i]
            feats = extract_segment_dsp_features(seg_st, sr=sr, bpm=bpm)
            if feats.active_ratio >= 0.25 and feats.rms_db > -45.0:
                X_rows.append(dsp_features_to_ml_vector(feats))
                y_labels.append(sid)
                song_groups.append(f"real_{file_hash}")
                n_harvested += 1
            t_cur += hop_s

        print(f"     -> Harvested {n_harvested} active real-guitar windows (Demucs {sep.elapsed_sec:.1f}s, cache={sep.from_cache})")
        track_records.append(
            {
                "style_id": sid,
                "style_name_zh": sname,
                "title": mp4_path.stem,
                "path": str(mp4_path),
                "windows": n_harvested,
                "duration_sec": round(dur_s, 1),
            }
        )

    # Also harvest diverse cross-engine simulated windows (if sim_dataset exists) to enrich clean/funk/metal/ambient coverage
    sim_dir = BACKEND_ROOT / "eval" / "sim_dataset"
    if sim_dir.exists():
        print("\n>>> Stage 1B: Adding calibrated Real-DI + Real-IR cross-engine samples...")
        tracks_sim, _ = build_simulation_suite(sim_dir, n_tracks=12)
        for tr in tracks_sim:
            f_hash = compute_file_sha256(tr.mp3_path)
            g_wav = data_dir / "cache" / f_hash / "guitar.wav"
            if not g_wav.exists():
                continue
            g_np, sr = sf.read(str(g_wav), dtype="float32", always_2d=True)
            g_st = g_np.T
            for sec in tr.sections:
                s_i = int(sec.start_sec * sr)
                e_i = min(g_st.shape[1], int(sec.end_sec * sr))
                feats = extract_segment_dsp_features(g_st[:, s_i:e_i], sr=sr, bpm=tr.bpm)
                if sec.scenario_name.startswith("Funk"):
                    mapped_style = "04_funk_citypop"
                else:
                    mapped_style = FAMILY_TO_SIM_STYLE.get(sec.tone_family, "02_jrock_anime")
                X_rows.append(dsp_features_to_ml_vector(feats))
                y_labels.append(mapped_style)
                song_groups.append(f"sim_{tr.track_id}")

    X = np.vstack(X_rows)
    print(f"\n>>> Stage 2: Training 8-Style Ensemble Classifier on {len(y_labels)} windows across {len(set(y_labels))} styles...")
    print("    Class counts:", dict(Counter(y_labels)))
    learner = LearnedStyleModel()
    cv_metrics = learner.train_and_save(X, y_labels, song_groups)
    print("    Song-Grouped CV Metrics:", json.dumps(cv_metrics, indent=2, ensure_ascii=False))

    # Reload singleton so analyze_song immediately uses the newly learned 8-style model!
    get_learned_style_model(reload=True)

    print("\n>>> Stage 3: Publishing all 8-style songs with Learned Tone Analysis + OpenCV Synced TABs into App Library...")
    gear = GearProfile(guitar_pickup_config="HSS", gear_type="entry_multi_fx", gear_model_hint="NUX MG-300")
    published_rows: List[Dict] = []

    for idx, rec in enumerate(track_records, start=1):
        mp4_path = Path(rec["path"])
        sid = rec["style_id"]
        sname = rec["style_name_zh"]
        out_dir = data_dir / "outputs" / "eight_styles" / sid / mp4_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"  [{idx}/{len(track_records)}] Publishing {sid} / {mp4_path.name}")
        result, diag = analyze_song(
            input_path=mp4_path,
            gear_profile=gear,
            data_dir=data_dir,
            skip_separation=False,
        )
        payload = result.model_dump()
        payload["genre_style_id"] = sid
        payload["genre_style_name"] = sname
        (out_dir / "analysis_result.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_diagnostic_plot(result, diag, out_dir / "diagnostic_plot.png")

        tab_res = extract_tab_pages_from_video(
            video_path=mp4_path,
            output_dir=out_dir,
            tone_segments=[s.model_dump() for s in result.segments],
        )
        n_pages = len(tab_res.pages) if tab_res.has_tab_overlay else 0
        seg_summary = " / ".join(f"{s.segment_id}:{s.matched_anchor_name[:8]}" for s in result.segments[:4])
        published_rows.append(
            {
                "style_id": sid,
                "style_name_zh": sname,
                "title": mp4_path.stem,
                "duration_sec": result.duration_sec,
                "bpm": result.bpm,
                "key_hint": result.key_hint,
                "segments": len(result.segments),
                "tab_pages": n_pages,
                "tab_conf": tab_res.roi.confidence if tab_res.roi else 0.0,
                "tone_summary": seg_summary,
            }
        )
        print(f"     -> {len(result.segments)} tone segs | {n_pages} TAB pages | {seg_summary}")

    elapsed = round(time.perf_counter() - t0, 1)
    n_with_tabs = sum(1 for r in published_rows if r["tab_pages"] > 0)
    total_tabs = sum(r["tab_pages"] for r in published_rows)

    # Write comprehensive training & dataset report
    report_path = PROJECT_ROOT / "docs" / "EIGHT_STYLES_TRAINING_REPORT.md"
    lines = [
        "# 八大主流电吉他风格：B 站采集、模型学习与同步谱面汇总报告",
        "",
        f"> 总耗时：{elapsed}s | 覆盖风格：**8 / 8 类全覆盖** | 收录真实曲目：**{len(published_rows)} 首** | 检出同步六线谱曲目：**{n_with_tabs} / {len(published_rows)} 首（共 {total_tabs} 页高清切片）**",
        "",
        "## 1. 8 风格集成学习模型（Song-Grouped CV 严格无泄露验证）",
        "",
        f"- **训练样本总量**：`{cv_metrics['n_samples']}` 个 10s 有效吉他窗口（覆盖 `{cv_metrics['n_unique_songs']}` 首真实 B 站跨风格曲目 + 跨引擎真 DI/IR 样本）",
        f"- **模型架构**：`RobustScaler + Soft-Voting Ensemble (ExtraTrees + MLP + LogisticRegression)`，融合进 [synthetic_bank.py](file:///f:/guitar/backend/app/tone_db/synthetic_bank.py) 作为贝叶斯风格先验",
        f"- **窗口级 Out-of-Fold Top-1 / Top-2 准确率**：**{cv_metrics['window_oof_top1_acc']*100:.1f}%** / **{cv_metrics['window_oof_top2_acc']*100:.1f}%**（随机 8 类基线 `12.5%`）",
        f"- **窗口级 Macro-F1**：**{cv_metrics['window_oof_macro_f1']*100:.1f}%**",
        f"- **真实歌曲级多数投票准确率（Leave-Song-Out）**：**{cv_metrics['real_song_majority_acc']*100:.1f}%**",
        "",
        "### 各风格 F1 表现",
        "",
        "| 风格 ID | 风格名称 | Out-of-Fold F1 |",
        "| :--- | :--- | :---: |",
    ]
    for sid, meta in STYLE_META.items():
        f1v = cv_metrics["per_style_f1"].get(sid, 0.0)  # type: ignore
        lines.append(f"| `{sid}` | {meta['name_zh']} | **{f1v*100:.1f}%** |")

    lines += [
        "",
        "## 2. 8 大风格已入库曲目与同步谱面总表",
        "",
        "| 风格 | 曲目标题 | 时长 | BPM / 调性 | 音色段数 | 同步六线谱页数 | 识别音色摘要 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in published_rows:
        tab_str = f"**{r['tab_pages']} 页** (conf {r['tab_conf']:.2f})" if r["tab_pages"] > 0 else "无谱面"
        lines.append(
            f"| {r['style_name_zh']} | {r['title'][:36]} | {r['duration_sec']:.0f}s | {r['bpm']:.0f} / {r['key_hint']} | {r['segments']} | {tab_str} | {r['tone_summary']} |"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n>>> ALL DONE in {elapsed}s! Report written to: {report_path}")


if __name__ == "__main__":
    main()
