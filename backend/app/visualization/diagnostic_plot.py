from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.pipeline import DiagnosticContext
from app.schemas.tone import SongAnalysisResult

# Restrained Night Foundry palette: matches frontend tokens.css (--color-paper / --color-paper-2 / --color-accent)
_BG_OUTER = "#1B1C22"
_BG_PANEL = "#23252C"
_BORDER = "#343742"
_TEXT_MAIN = "#ECEAE4"
_TEXT_MUTED = "#8E93A2"
_ACCENT = "#D99A4E"
_SLATE_LIGHT = "#A2A8B8"
_SLATE_MID = "#697082"
_SEG_SHADES = ["#3B404E", "#484E5E", "#333844", "#424858", "#383D4A", "#4C5364"]


def _configure_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def save_diagnostic_plot(
    result: SongAnalysisResult,
    diag: DiagnosticContext,
    output_png: Path,
) -> Path:
    """Render a unified monochrome + single-amber-accent 4-panel DSP diagnostic chart."""
    _configure_fonts()
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12.5), dpi=130)
    fig.patch.set_facecolor(_BG_OUTER)
    for ax in axes:
        ax.set_facecolor(_BG_PANEL)
        ax.tick_params(colors=_TEXT_MUTED, labelsize=8.5)
        ax.grid(axis="y", color=_BORDER, linewidth=0.6, alpha=0.55)
        for spine in ax.spines.values():
            spine.set_color(_BORDER)
            spine.set_linewidth(0.8)

    short_name = Path(result.source_file).stem
    if len(short_name) > 42:
        short_name = short_name[:40] + "…"
    fig.suptitle(
        f"DSP 声学诊断报告  ·  {short_name}  "
        f"({result.bpm:.1f} BPM  |  {result.key_hint}  |  {result.duration_sec:.1f}s)",
        color=_TEXT_MAIN,
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel 1: Isolated Guitar Waveform + Monochrome Luminance Segments ---
    ax0 = axes[0]
    y = diag.guitar_mono
    sr = diag.sample_rate
    step = max(1, len(y) // 12000)
    t_wav = np.arange(0, len(y), step) / sr
    ax0.plot(t_wav, y[::step], color=_SLATE_LIGHT, linewidth=0.55, alpha=0.9)
    for idx, seg in enumerate(result.segments):
        shade = _SEG_SHADES[idx % len(_SEG_SHADES)]
        ax0.axvspan(seg.start_sec, seg.end_sec, color=shade, alpha=0.45)
        if idx > 0:
            ax0.axvline(seg.start_sec, color=_ACCENT, linestyle="--", linewidth=1.1, alpha=0.85)
        mid_t = 0.5 * (seg.start_sec + seg.end_sec)
        ax0.text(
            mid_t,
            0.84,
            f"{seg.segment_id} · {seg.matched_anchor_name[:10]}",
            color=_TEXT_MAIN,
            fontsize=8.2,
            ha="center",
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=_BG_OUTER, alpha=0.85, edgecolor=_BORDER),
        )
    ax0.set_xlim(0, result.duration_sec)
    ax0.set_ylim(-1.0, 1.0)
    ax0.set_ylabel("波形幅度", color=_TEXT_MUTED, fontsize=9.5)
    ax0.set_title("1. 分离吉他轨波形与自动音色分段", color=_TEXT_MAIN, fontsize=10, loc="left")

    # --- Panel 2: Novelty Curve ---
    ax1 = axes[1]
    ax1.fill_between(
        diag.seg_result.novelty_times,
        diag.seg_result.novelty_curve,
        color=_SLATE_MID,
        alpha=0.35,
    )
    ax1.plot(
        diag.seg_result.novelty_times,
        diag.seg_result.novelty_curve,
        color=_SLATE_LIGHT,
        linewidth=1.4,
        label="音色突变度 (Novelty)",
    )
    for seg in result.segments[1:]:
        ax1.axvline(seg.start_sec, color=_ACCENT, linestyle="--", linewidth=1.25)
    ax1.set_xlim(0, result.duration_sec)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("突变度", color=_TEXT_MUTED, fontsize=9.5)
    ax1.set_title("2. 音色突变检测曲线（琥珀虚线为分段切点）", color=_TEXT_MAIN, fontsize=10, loc="left")
    ax1.legend(loc="upper right", facecolor=_BG_OUTER, edgecolor=_BORDER, labelcolor=_TEXT_MUTED, fontsize=8.2)

    # --- Panel 3: Gain Index (Amber Accent) + Crest Factor (Neutral Gray) ---
    ax2 = axes[2]
    t_c = diag.curves["times"]
    ax2.plot(t_c, diag.curves["gain_proxy"], color=_ACCENT, linewidth=1.8, label="失真/增益指数 (0-10)")
    ax2.set_xlim(0, result.duration_sec)
    ax2.set_ylim(0, 10.5)
    ax2.set_ylabel("增益指数", color=_ACCENT, fontsize=9.5)
    ax2_r = ax2.twinx()
    ax2_r.plot(t_c, diag.curves["crest_db"], color=_SLATE_LIGHT, linewidth=1.25, alpha=0.85, linestyle="--", label="波峰因数 Crest (dB)")
    ax2_r.set_ylabel("Crest (dB)", color=_SLATE_LIGHT, fontsize=9.5)
    ax2_r.tick_params(colors=_TEXT_MUTED, labelsize=8.5)
    ax2_r.set_ylim(4, 24)
    for sp in ax2_r.spines.values():
        sp.set_color(_BORDER)
    for seg in result.segments[1:]:
        ax2.axvline(seg.start_sec, color=_BORDER, linestyle=":", linewidth=1.0)
    ax2.set_title("3. 增益强度与动态波峰因数随时间变化", color=_TEXT_MAIN, fontsize=10, loc="left")
    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(
        lines_l + lines_r,
        labels_l + labels_r,
        loc="upper right",
        facecolor=_BG_OUTER,
        edgecolor=_BORDER,
        labelcolor=_TEXT_MUTED,
        fontsize=8.2,
    )

    # --- Panel 4: Per-Segment 5-Band LTAS EQ Spectrum (Monochrome Shades + Amber on Peak Gain Segment) ---
    ax3 = axes[3]
    band_keys = [
        "low_80_250",
        "low_mid_250_700",
        "high_mid_700_2000",
        "high_2000_5000",
        "presence_5000_8000",
    ]
    band_labels = [
        "低频\n80-250Hz",
        "低中频\n250-700Hz",
        "高中频\n700-2kHz",
        "高频\n2k-5kHz",
        "临场度\n5k-8kHz",
    ]
    x = np.arange(len(band_keys))
    n_segs = max(1, len(result.segments))
    width = min(0.72 / n_segs, 0.22)
    max_gain_idx = int(np.argmax([s.dsp_features.gain_score for s in result.segments])) if result.segments else 0
    gray_ramp = np.linspace(0.45, 0.78, max(n_segs, 2))
    for idx, seg in enumerate(result.segments):
        vals = [seg.dsp_features.ltas_bands_db[k] for k in band_keys]
        offset = (idx - (n_segs - 1) / 2.0) * width
        if idx == max_gain_idx:
            bar_color = _ACCENT
        else:
            g = int(gray_ramp[idx] * 200)
            bar_color = f"#{g:02x}{g+4:02x}{min(255, g+14):02x}"
        ax3.bar(
            x + offset,
            vals,
            width=width * 0.9,
            color=bar_color,
            alpha=0.88,
            label=f"{seg.segment_id} ({seg.start_sec:.0f}-{seg.end_sec:.0f}s): Gain {seg.dsp_features.gain_score:.1f}",
        )
    ax3.axhline(0.0, color=_BORDER, linewidth=1.0)
    ax3.set_xticks(x)
    ax3.set_xticklabels(band_labels, color=_TEXT_MUTED, fontsize=9)
    ax3.set_ylabel("相对能量 (dB)", color=_TEXT_MUTED, fontsize=9.5)
    ax3.set_title("4. 各段落五频段 EQ 能量分布（仅最高增益段用琥珀色标注）", color=_TEXT_MAIN, fontsize=10, loc="left")
    ax3.legend(
        loc="upper right",
        ncol=min(3, n_segs),
        facecolor=_BG_OUTER,
        edgecolor=_BORDER,
        labelcolor=_TEXT_MUTED,
        fontsize=8,
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(str(output_png), facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_png
