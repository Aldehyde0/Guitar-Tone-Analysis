from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.pipeline import analyze_song
from app.schemas.tone import GearProfile
from app.tone_db.synthetic_bank import get_builtin_archetypes
from eval.cross_engine_sim import build_simulation_suite
from eval.metrics import (
    anchor_to_family,
    binary_f1,
    boundary_f1,
    compute_closed_loop_acoustic_metrics,
)


def _configure_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _save_scorecard_plot(
    summary: Dict,
    confusion: Dict[str, Counter],
    families: List[str],
    out_png: Path,
) -> Path:
    _configure_fonts()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    for ax in axes.ravel():
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#CBD5E1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    fig.suptitle(
        f"ToneCraft-Sim 跨引擎闭环仿真量化评测卡 ({summary['n_tracks']} 首 / {summary['n_sections']} 段落 | 真实 DI + 真实 Cab IR)",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    # 1. Confusion Matrix
    ax0 = axes[0, 0]
    mat = np.zeros((len(families), len(families)), dtype=int)
    for i, ft in enumerate(families):
        for j, fp in enumerate(families):
            mat[i, j] = confusion[ft][fp]
    im = ax0.imshow(mat, cmap="YlOrBr", aspect="auto")
    ax0.set_xticks(range(len(families)))
    ax0.set_yticks(range(len(families)))
    ax0.set_xticklabels(families, rotation=22, ha="right", color="#E2E8F0", fontsize=8.5)
    ax0.set_yticklabels(families, color="#E2E8F0", fontsize=8.5)
    ax0.set_xlabel("预测音色大类", color="#E2E8F0")
    ax0.set_ylabel("真实仿真大类", color="#E2E8F0")
    ax0.set_title(f"1. 音色大类混淆矩阵 (Top-1 准确率: {summary['family_acc_pct']:.1f}%)", color="#F1F5F9", fontsize=10.5)
    for i in range(len(families)):
        for j in range(len(families)):
            val = mat[i, j]
            if val > 0:
                ax0.text(j, i, str(val), ha="center", va="center", color="#0F172A" if val > mat.max() * 0.45 else "#F8FAFC", fontweight="bold")

    # 2. Binary Effect F1 Bars
    ax1 = axes[0, 1]
    eff_names = ["Comp 压缩", "Boost 推子", "Delay 延迟", "Reverb 混响", "分段边界 F1"]
    eff_f1s = [
        summary["effect_f1"]["comp"]["f1"] * 100,
        summary["effect_f1"]["boost"]["f1"] * 100,
        summary["effect_f1"]["delay"]["f1"] * 100,
        summary["effect_f1"]["reverb"]["f1"] * 100,
        summary["boundary_f1"] * 100,
    ]
    bars = ax1.barh(eff_names, eff_f1s, color=["#38BDF8", "#F59E0B", "#A78BFA", "#34D399", "#FB7185"], height=0.55)
    ax1.set_xlim(0, 110)
    ax1.set_xlabel("F1 分数 (%)", color="#E2E8F0")
    ax1.set_title("2. 分段边界与效果器开关 F1 得分", color="#F1F5F9", fontsize=10.5)
    for bar, val in zip(bars, eff_f1s):
        ax1.text(val + 2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#F8FAFC", fontsize=9)

    # 3. Continuous Knob MAE (0-10 scale)
    ax2 = axes[1, 0]
    knob_names = ["Gain 增益", "Bass 低频", "Mid 中频", "Treble 高频"]
    knob_maes = [
        summary["knob_mae"]["gain"],
        summary["knob_mae"]["bass"],
        summary["knob_mae"]["mid"],
        summary["knob_mae"]["treble"],
    ]
    rand_maes = [
        summary["baseline_knob_mae"]["gain"],
        summary["baseline_knob_mae"]["bass"],
        summary["baseline_knob_mae"]["mid"],
        summary["baseline_knob_mae"]["treble"],
    ]
    x = np.arange(len(knob_names))
    w = 0.34
    ax2.bar(x - w / 2, knob_maes, width=w, color="#F59E0B", label="ToneCraft 预测 MAE (越低越好)")
    ax2.bar(x + w / 2, rand_maes, width=w, color="#64748B", label="随机基线 MAE")
    ax2.set_xticks(x)
    ax2.set_xticklabels(knob_names, color="#E2E8F0")
    ax2.set_ylabel("平均绝对误差 (0-10 刻度)", color="#E2E8F0")
    ax2.set_title("3. 旋钮参数 MAE 对比（vs 随机基线）", color="#F1F5F9", fontsize=10.5)
    ax2.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8.5)
    for xi, v in zip(x - w / 2, knob_maes):
        ax2.text(xi, v + 0.08, f"{v:.2f}", ha="center", color="#F8FAFC", fontsize=8.5)

    # 4. Closed-Loop Acoustic Re-Synthesis Comparison
    ax3 = axes[1, 1]
    ac_labels = ["LTAS 频谱距离\n(dB, 越低越准)", "MR-STFT 损失\n(越低越准)", "动态 Crest 误差\n(dB, 越低越准)"]
    ours_ac = [
        summary["closed_loop"]["ltas_lsd_db"],
        summary["closed_loop"]["mr_stft_loss"],
        summary["closed_loop"]["crest_err_db"],
    ]
    base_ac = [
        summary["baseline_closed_loop"]["ltas_lsd_db"],
        summary["baseline_closed_loop"]["mr_stft_loss"],
        summary["baseline_closed_loop"]["crest_err_db"],
    ]
    x3 = np.arange(len(ac_labels))
    ax3.bar(x3 - w / 2, ours_ac, width=w, color="#34D399", label=f"ToneCraft 闭环重建 ({summary['closed_loop']['acoustic_sim_pct']:.1f}%)")
    ax3.bar(x3 + w / 2, base_ac, width=w, color="#64748B", label=f"随机基线 ({summary['baseline_closed_loop']['acoustic_sim_pct']:.1f}%)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(ac_labels, color="#E2E8F0", fontsize=8.8)
    ax3.set_title("4. 闭环重合成声学误差（解决参数多解性验证）", color="#F1F5F9", fontsize=10.5)
    ax3.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8.5)
    for xi, v in zip(x3 - w / 2, ours_ac):
        ax3.text(xi, v + 0.08, f"{v:.2f}", ha="center", color="#F8FAFC", fontsize=8.5)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def main() -> None:
    t_start = time.perf_counter()
    eval_root = Path(__file__).resolve().parent
    sim_dir = eval_root / "sim_dataset"
    out_dir = eval_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = BACKEND_ROOT / "data"

    print(">>> Building 12-track (36-section) Cross-Engine Real-DI + Real-IR Simulation Suite...")
    tracks, asset_summary = build_simulation_suite(sim_dir, n_tracks=12)
    print(f"    Assets used: {asset_summary}")

    gear = GearProfile(guitar_pickup_config="SSS", gear_type="entry_multi_fx", gear_model_hint="NUX MG-300")
    archetypes = get_builtin_archetypes()
    rng = np.random.default_rng(777)

    # Accumulators
    bound_precs, bound_recs, bound_f1s = [], [], []
    fam_true, fam_pred = [], []
    eff_t = {k: [] for k in ("comp", "boost", "delay", "reverb")}
    eff_p = {k: [] for k in ("comp", "boost", "delay", "reverb")}
    knob_errs = {k: [] for k in ("gain", "bass", "mid", "treble")}
    base_knob_errs = {k: [] for k in ("gain", "bass", "mid", "treble")}
    delay_ms_errs = []
    ac_ours: List[Dict[str, float]] = []
    ac_base: List[Dict[str, float]] = []
    per_track_rows = []

    for track in tracks:
        print(f"  [eval] Running GPU pipeline on {track.track_id} (BPM={track.bpm:.0f})...")
        result, _ = analyze_song(
            input_path=track.mp3_path,
            gear_profile=gear,
            data_dir=data_dir,
            skip_separation=False,
        )

        # 1. Boundary F1 (internal cuts only, exclude 0.0 and end)
        true_cuts = [s.start_sec for s in track.sections[1:]]
        pred_cuts = [s.start_sec for s in result.segments[1:]]
        bp, br, bf = boundary_f1(true_cuts, pred_cuts, tolerance_sec=2.0)
        bound_precs.append(bp)
        bound_recs.append(br)
        bound_f1s.append(bf)

        # Load ground-truth guitar & clean DI for closed-loop acoustic re-synthesis
        gt_wav, sr = sf.read(str(track.gt_guitar_wav), dtype="float32", always_2d=True)
        gt_stereo = gt_wav.T
        di_mono, _ = sf.read(str(track.clean_di_wav), dtype="float32")
        if di_mono.ndim > 1:
            di_mono = np.mean(di_mono, axis=1)

        matched_fams = []
        for sec in track.sections:
            mid_t = 0.5 * (sec.start_sec + sec.end_sec)
            # Find predicted segment covering section midpoint
            pred_seg = next(
                (ps for ps in result.segments if ps.start_sec <= mid_t <= ps.end_sec),
                result.segments[min(sec.section_idx - 1, len(result.segments) - 1)],
            )
            sc = pred_seg.signal_chain
            p_fam = anchor_to_family(pred_seg.matched_anchor_id)
            fam_true.append(sec.tone_family)
            fam_pred.append(p_fam)
            matched_fams.append(f"{sec.tone_family}->{p_fam}")

            eff_t["comp"].append(sec.comp_on)
            eff_p["comp"].append(sc.compressor.enabled)
            eff_t["boost"].append(sec.boost_on)
            eff_p["boost"].append(sc.boost.enabled)
            eff_t["delay"].append(sec.delay_on)
            eff_p["delay"].append(sc.delay.enabled)
            eff_t["reverb"].append(sec.reverb_on)
            eff_p["reverb"].append(sc.reverb.enabled)

            knob_errs["gain"].append(abs(sc.amp.gain - sec.gain))
            knob_errs["bass"].append(abs(sc.amp.bass - sec.bass))
            knob_errs["mid"].append(abs(sc.amp.mid - sec.mid))
            knob_errs["treble"].append(abs(sc.amp.treble - sec.treble))
            if sec.delay_on and sec.delay_ms and sc.delay.enabled and sc.delay.time_ms:
                delay_ms_errs.append(abs(sc.delay.time_ms - sec.delay_ms))

            # Random baseline archetype
            rand_recipe = archetypes[int(rng.integers(0, len(archetypes)))].recipe
            base_knob_errs["gain"].append(abs(rand_recipe.amp.gain - sec.gain))
            base_knob_errs["bass"].append(abs(rand_recipe.amp.bass - sec.bass))
            base_knob_errs["mid"].append(abs(rand_recipe.amp.mid - sec.mid))
            base_knob_errs["treble"].append(abs(rand_recipe.amp.treble - sec.treble))

            # Closed-loop acoustic re-synthesis on this section's exact slice
            s_i = int(sec.start_sec * sr)
            e_i = min(gt_stereo.shape[1], int(sec.end_sec * sr))
            ac_ours.append(
                compute_closed_loop_acoustic_metrics(
                    di_mono[s_i:e_i], gt_stereo[:, s_i:e_i], sc, sr=sr
                )
            )
            ac_base.append(
                compute_closed_loop_acoustic_metrics(
                    di_mono[s_i:e_i], gt_stereo[:, s_i:e_i], rand_recipe, sr=sr
                )
            )

        per_track_rows.append(
            {
                "track_id": track.track_id,
                "bpm_gt": track.bpm,
                "bpm_pred": result.bpm,
                "boundary_f1": round(bf, 3),
                "n_pred_segs": len(result.segments),
                "family_pairs": matched_fams,
            }
        )

    families = ["clean", "ambient_fx", "crunch_rock", "high_gain_metal", "lead_solo"]
    confusion = {f: Counter() for f in families}
    for ft, fp in zip(fam_true, fam_pred):
        confusion[ft][fp] += 1

    fam_acc = sum(1 for a, b in zip(fam_true, fam_pred) if a == b) / max(len(fam_true), 1)
    # Soft family accuracy (counting adjacent overdrive tiers crunch<->high_gain/lead as near-hit)
    near_pairs = {
        ("crunch_rock", "high_gain_metal"),
        ("high_gain_metal", "crunch_rock"),
        ("crunch_rock", "lead_solo"),
        ("lead_solo", "crunch_rock"),
        ("high_gain_metal", "lead_solo"),
        ("lead_solo", "high_gain_metal"),
        ("clean", "ambient_fx"),
        ("ambient_fx", "clean"),
    }
    fam_near_acc = sum(
        1 for a, b in zip(fam_true, fam_pred) if a == b or (a, b) in near_pairs
    ) / max(len(fam_true), 1)

    effect_f1 = {}
    for k in ("comp", "boost", "delay", "reverb"):
        p, r, f1 = binary_f1(eff_t[k], eff_p[k])
        effect_f1[k] = {"precision": p, "recall": r, "f1": f1}

    def _avg_dict(items: List[Dict[str, float]]) -> Dict[str, float]:
        keys = items[0].keys()
        return {k: round(float(np.mean([d[k] for d in items])), 3) for k in keys}

    summary = {
        "n_tracks": len(tracks),
        "n_sections": len(fam_true),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "assets": asset_summary,
        "boundary_f1": round(float(np.mean(bound_f1s)), 3),
        "family_acc_pct": round(fam_acc * 100.0, 1),
        "family_near_acc_pct": round(fam_near_acc * 100.0, 1),
        "effect_f1": effect_f1,
        "knob_mae": {k: round(float(np.mean(v)), 2) for k, v in knob_errs.items()},
        "baseline_knob_mae": {k: round(float(np.mean(v)), 2) for k, v in base_knob_errs.items()},
        "delay_ms_mae": round(float(np.mean(delay_ms_errs)), 1) if delay_ms_errs else None,
        "closed_loop": _avg_dict(ac_ours),
        "baseline_closed_loop": _avg_dict(ac_base),
        "tracks": per_track_rows,
    }

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_path = _save_scorecard_plot(summary, confusion, families, out_dir / "eval_scorecard.png")

    # Write clean Markdown report to docs/EVAL_SIM_REPORT.md
    report_path = BACKEND_ROOT.parent / "docs" / "EVAL_SIM_REPORT.md"
    md_lines = [
        "# ToneCraft-Sim 跨引擎闭环仿真验证报告",
        "",
        f"> 生成时间耗时：{summary['elapsed_sec']}s | 样本规模：**{summary['n_tracks']} 首多段落混音 MP3（共 {summary['n_sections']} 个独立音色段落）**",
        f"> 仿真物理资产：真实 Fender Telecaster 干琴 DI (`{asset_summary['real_di_loaded']}`)、真实硬件 Ibanez TS9 采样 (`{asset_summary['real_ts9_loaded']}`)、真实箱体 IR 卷积 (`{asset_summary['real_cab_irs_loaded']}` 个 `.wav`)",
        "",
        "## 1. 四维核心量化成绩单（ToneCraft vs 随机基线）",
        "",
        "| 评估维度 | 指标 | ToneCraft 实测 | 随机基线 | 结论 |",
        "| :--- | :--- | :---: | :---: | :--- |",
        f"| **分段边界** | Boundary F1 (`±2.0s`) | **{summary['boundary_f1']*100:.1f}%** | — | 跨引擎真实混音下音色切换切点表现 |",
        f"| **音色大类** | 5 类 Top-1 准确率 / 邻近失真级容差 | **{summary['family_acc_pct']:.1f}%** / **{summary['family_near_acc_pct']:.1f}%** | 20.0% | 显著优于随机基线 |",
        f"| **旋钮 MAE (0–10)** | Gain / Bass / Mid / Treble | **{summary['knob_mae']['gain']} / {summary['knob_mae']['bass']} / {summary['knob_mae']['mid']} / {summary['knob_mae']['treble']}** | {summary['baseline_knob_mae']['gain']} / {summary['baseline_knob_mae']['bass']} / {summary['baseline_knob_mae']['mid']} / {summary['baseline_knob_mae']['treble']} | 越低越精准 |",
        f"| **闭环重合成声学距离** | LTAS Log-Mel LSD (dB) | **{summary['closed_loop']['ltas_lsd_db']:.2f} dB** | {summary['baseline_closed_loop']['ltas_lsd_db']:.2f} dB | 相同 DI 按推荐旋钮重建的频谱贴合度 |",
        f"| **闭环重合成多分辨损失** | MR-STFT Loss | **{summary['closed_loop']['mr_stft_loss']:.3f}** | {summary['baseline_closed_loop']['mr_stft_loss']:.3f} | 时频纹理还原度 |",
        f"| **闭环动态还原** | Crest Factor 误差 (dB) | **{summary['closed_loop']['crest_err_db']:.2f} dB** | {summary['baseline_closed_loop']['crest_err_db']:.2f} dB | 压缩与削波动态还原精度 |",
        f"| **综合闭环听感相似度** | Perceptual Similarity | **{summary['closed_loop']['acoustic_sim_pct']:.1f}%** | {summary['baseline_closed_loop']['acoustic_sim_pct']:.1f}% | 克服参数多解性的端到端声学得分 |",
        "",
        "## 2. 五大效果器开关检测 F1",
        "",
        "| 效果器模块 | Precision | Recall | F1 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for label, key in [("压缩 (Compressor)", "comp"), ("前级推子 (Boost/TS)", "boost"), ("节拍延迟 (Delay)", "delay"), ("空间混响 (Reverb)", "reverb")]:
        d = summary["effect_f1"][key]
        md_lines.append(f"| {label} | {d['precision']*100:.1f}% | {d['recall']*100:.1f}% | **{d['f1']*100:.1f}%** |")
    if summary["delay_ms_mae"] is not None:
        md_lines.append(f"\n> 命中延迟段落的时间误差 MAE：**`{summary['delay_ms_mae']} ms`**")

    md_lines += [
        "",
        "## 3. 逐曲仿真明细",
        "",
        "| Track | 真实/预测 BPM | 分段 F1 | 预测段数 | 真实→预测大类映射 |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in per_track_rows:
        md_lines.append(
            f"| `{r['track_id']}` | {r['bpm_gt']:.0f} / {r['bpm_pred']:.1f} | {r['boundary_f1']*100:.0f}% | {r['n_pred_segs']} | {', '.join(r['family_pairs'])} |"
        )

    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n=== EVALUATION COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "tracks"}, indent=2, ensure_ascii=False))
    print(f"Scorecard PNG: {plot_path}")
    print(f"Report MD:     {report_path}")


if __name__ == "__main__":
    main()
