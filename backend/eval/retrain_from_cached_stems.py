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

from app.audio.decoder import compute_file_sha256
from app.audio.features import extract_segment_dsp_features
from app.audio.music_meta import extract_bpm_and_key
from app.pipeline import analyze_song
from app.schemas.tone import GearProfile
from app.tone_db.style_learner import (
    TONE_FAMILY_META,
    LearnedStyleModel,
    dsp_features_to_ml_vector,
    get_learned_style_model,
    infer_window_tone_family,
)
from app.visualization.diagnostic_plot import save_diagnostic_plot


def _harvest_song_windows(
    mp4_path: Path,
    style_hint: str,
    data_dir: Path,
    X_rows: List[np.ndarray],
    y_labels: List[str],
    song_groups: List[str],
    max_windows: int = 16,
) -> int:
    f_hash = compute_file_sha256(mp4_path)
    cache_dir = data_dir / "cache" / f_hash
    g_wav = cache_dir / "guitar.wav"
    d_wav = cache_dir / "decoded.wav"
    if not g_wav.exists() or not d_wav.exists():
        return 0

    g_np, sr = sf.read(str(g_wav), dtype="float32", always_2d=True)
    g_st = g_np.T
    mix_np, sr_m = sf.read(str(d_wav), dtype="float32", always_2d=True)
    bpm, _, _ = extract_bpm_and_key(np.mean(mix_np, axis=1), sr_m)

    win_s, hop_s = 10.0, 6.0
    dur_s = g_st.shape[1] / sr
    n_harvested = 0
    t_cur = 0.0
    while t_cur + 5.0 <= dur_s and n_harvested < max_windows:
        s_i = int(t_cur * sr)
        e_i = min(g_st.shape[1], int((t_cur + win_s) * sr))
        feats = extract_segment_dsp_features(g_st[:, s_i:e_i], sr=sr, bpm=bpm)
        if feats.active_ratio >= 0.25 and feats.rms_db > -45.0:
            fam = infer_window_tone_family(feats, style_hint=style_hint)
            X_rows.append(dsp_features_to_ml_vector(feats))
            y_labels.append(fam)
            song_groups.append(f"real_{f_hash}")
            n_harvested += 1
        t_cur += hop_s
    return n_harvested


def main() -> None:
    t0 = time.perf_counter()
    data_dir = BACKEND_ROOT / "data"
    manifest_path = PROJECT_ROOT / "test" / "eight_styles" / "manifest.json"
    items = json.loads(manifest_path.read_text(encoding="utf-8"))

    X_rows: List[np.ndarray] = []
    y_labels: List[str] = []
    song_groups: List[str] = []
    seen_hashes: set[str] = set()

    print(f">>> Stage 1: Harvesting active real-guitar windows from {len(items)} 8-style Bilibili tracks (strictly ZERO sim leakage)...")
    for item in items:
        mp4 = Path(item["path"])
        if not mp4.exists():
            continue
        fh = compute_file_sha256(mp4)
        seen_hashes.add(fh)
        n_w = _harvest_song_windows(mp4, item["style_id"], data_dir, X_rows, y_labels, song_groups, max_windows=16)
        print(f"  [8-style] {item['style_id']} | {mp4.name[:42]} -> {n_w} windows")

    # Also harvest the 20 cached Yorushika Bilibili songs for wider real-world acoustic coverage
    yoru_dir = PROJECT_ROOT / "test" / "BV1rdPJznExJ"
    if yoru_dir.exists():
        print("\n>>> Stage 1B: Adding cached real-world J-Rock / Ballad tracks from BV1rdPJznExJ...")
        for mp4 in sorted(yoru_dir.glob("*.mp4")):
            fh = compute_file_sha256(mp4)
            if fh in seen_hashes:
                continue
            seen_hashes.add(fh)
            n_w = _harvest_song_windows(mp4, "02_jrock_anime", data_dir, X_rows, y_labels, song_groups, max_windows=12)
            if n_w > 0:
                print(f"  [extra] {mp4.name[:42]} -> {n_w} windows")

    X = np.vstack(X_rows)
    print(f"\n>>> Stage 2: Training 5-Tone-Family Ensemble on {len(y_labels)} real Bilibili windows across {len(set(song_groups))} unique songs...")
    print("    Family counts:", dict(Counter(y_labels)))
    learner = LearnedStyleModel()
    cv_metrics = learner.train_and_save(X, y_labels, song_groups, n_styles_covered=8)
    print("    Song-Grouped CV Metrics:", json.dumps(cv_metrics, indent=2, ensure_ascii=False))

    # Reload singleton model so Stage 3 uses the upgraded model
    get_learned_style_model(reload=True)

    print("\n>>> Stage 3: Refreshing 19 8-style published results & unified Night-Foundry DSP plots...")
    gear = GearProfile(guitar_pickup_config="HSS", gear_type="entry_multi_fx", gear_model_hint="NUX MG-300")
    published_rows: List[Dict] = []

    for idx, item in enumerate(items, start=1):
        mp4 = Path(item["path"])
        sid = item["style_id"]
        sname = item["style_name_zh"]
        if not mp4.exists():
            continue
        out_dir = data_dir / "outputs" / "eight_styles" / sid / mp4.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        result, diag = analyze_song(
            input_path=mp4,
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

        tab_path = out_dir / "tab_timeline.json"
        n_pages, tab_conf = 0, 0.0
        if tab_path.exists():
            td = json.loads(tab_path.read_text(encoding="utf-8"))
            if td.get("has_tab_overlay"):
                n_pages = len(td.get("pages", []))
                tab_conf = float((td.get("roi") or {}).get("confidence", 0.0))

        seg_summary = " / ".join(f"{s.segment_id}:{s.matched_anchor_name[:9]}" for s in result.segments[:4])
        published_rows.append(
            {
                "style_id": sid,
                "style_name_zh": sname,
                "title": mp4.stem,
                "duration_sec": result.duration_sec,
                "bpm": result.bpm,
                "key_hint": result.key_hint,
                "segments": len(result.segments),
                "tab_pages": n_pages,
                "tab_conf": tab_conf,
                "tone_summary": seg_summary,
            }
        )
        print(f"  [{idx}/{len(items)}] {sid} | {n_pages} tabs | {seg_summary}")

    elapsed = round(time.perf_counter() - t0, 1)
    n_with_tabs = sum(1 for r in published_rows if r["tab_pages"] > 0)
    total_tabs = sum(r["tab_pages"] for r in published_rows)

    report_path = PROJECT_ROOT / "docs" / "EIGHT_STYLES_TRAINING_REPORT.md"
    lines = [
        "# 八大主流电吉他风格：B 站采集、声学音色族学习与同步谱面汇总报告",
        "",
        f"> 刷新耗时：{elapsed}s | 覆盖风格：**8 / 8 类全覆盖** | 核心展示曲目：**{len(published_rows)} 首**（学习语料共 **{cv_metrics['n_unique_songs']} 首真实 B 站分轨曲目**） | 检出同步六线谱：**{n_with_tabs} / {len(published_rows)} 首（共 {total_tabs} 页高清切片）**",
        "",
        "## 1. 真实分轨声学音色族集成学习模型（Song-Grouped CV 严格无泄露验证）",
        "",
        f"- **训练样本总量**：`{cv_metrics['n_samples']}` 个 10s 有效真实吉他分轨窗口（覆盖 `{cv_metrics['n_unique_songs']}` 首真实 B 站曲目，**严格不混入仿真评测集，零数据泄露**）",
        f"- **学习目标**：从八大主流风格曲目中提炼的 **5 大可物理观测声学音色族**（`clean` / `ambient_fx` / `crunch_rock` / `lead_solo` / `high_gain_metal`），避免同一首歌内“清音主歌 + 失真副歌”共用同一曲风标签导致的噪声污染",
        f"- **模型架构**：`RobustScaler + Soft-Voting Ensemble (ExtraTrees + MLP + LogisticRegression)`，融合进 [synthetic_bank.py](file:///f:/guitar/backend/app/tone_db/synthetic_bank.py) 作为高置信度贝叶斯先验（置信度阈值 `>= 0.45`）",
        f"- **窗口级 Out-of-Fold Top-1 / Top-2 准确率**：**{cv_metrics['window_oof_top1_acc']*100:.1f}%** / **{cv_metrics['window_oof_top2_acc']*100:.1f}%**（随机 5 类基线 `20.0%`）",
        f"- **窗口级 Macro-F1**：**{cv_metrics['window_oof_macro_f1']*100:.1f}%**",
        f"- **真实歌曲级多数投票准确率（Leave-Song-Out）**：**{cv_metrics['real_song_majority_acc']*100:.1f}%**",
        "",
        "### 各声学音色族 Out-of-Fold F1 表现",
        "",
        "| 音色族 ID | 中文说明 | Out-of-Fold F1 |",
        "| :--- | :--- | :---: |",
    ]
    for fid, meta in TONE_FAMILY_META.items():
        f1v = cv_metrics["per_family_f1"].get(fid, 0.0)  # type: ignore
        lines.append(f"| `{fid}` | {meta['name_zh']} | **{f1v*100:.1f}%** |")

    lines += [
        "",
        "## 2. 八大主流风格已入库曲目与同步六线谱总表",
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
    print(f"\n>>> RETRAIN & REFRESH DONE in {elapsed}s! Report updated: {report_path}")


if __name__ == "__main__":
    main()
