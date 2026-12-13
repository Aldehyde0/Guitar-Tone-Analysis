from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from eval.metrics import anchor_to_family

FAMILIES = ["clean", "ambient_fx", "crunch_rock", "lead_solo", "high_gain_metal"]
FAMILY_ZH = {
    "clean": "清音/抒情/Funk",
    "ambient_fx": "氛围/合唱延迟",
    "crunch_rock": "过载/英伦/日摇",
    "lead_solo": "歌唱感 Solo",
    "high_gain_metal": "高增益/音墙",
}


def _configure_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _find_analysis_file(outputs_root: Path, song_key: str) -> Path | None:
    for p in outputs_root.rglob("analysis_result.json"):
        if song_key in str(p.parent):
            return p
    return None


def _dominant_prediction(analysis: dict) -> Tuple[str, str, Dict[str, float]]:
    """Compute duration-weighted dominant tone family & top anchor across a song's segments."""
    fam_dur: Dict[str, float] = defaultdict(float)
    anchor_dur: Dict[str, float] = defaultdict(float)
    for seg in analysis.get("segments", []):
        dur = max(0.1, float(seg["end_sec"]) - float(seg["start_sec"]))
        aid = str(seg["matched_anchor_id"])
        fam = anchor_to_family(aid)
        fam_dur[fam] += dur
        anchor_dur[aid] += dur

    total = sum(fam_dur.values()) or 1.0
    fam_share = {k: round(v / total, 3) for k, v in fam_dur.items()}
    best_fam = max(fam_dur.items(), key=lambda kv: kv[1])[0] if fam_dur else "clean"
    best_anchor = max(anchor_dur.items(), key=lambda kv: kv[1])[0] if anchor_dur else ""
    return best_fam, best_anchor, fam_share


def _compute_macro_f1(y_true: List[str], y_pred: List[str], labels: List[str]) -> Tuple[float, Dict[str, dict]]:
    per_cls = {}
    f1s = []
    for cls in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_cls[cls] = {
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "support": support,
        }
        if support > 0:
            f1s.append(f1)
    return round(float(np.mean(f1s)) if f1s else 0.0, 4), per_cls


def save_confusion_heatmap(
    cm: np.ndarray,
    title: str,
    subtitle: str,
    out_png: Path,
) -> Path:
    _configure_fonts()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=140)
    fig.patch.set_facecolor("#1B1C22")
    ax.set_facecolor("#23252C")

    im = ax.imshow(cm, cmap="YlOrBr", aspect="auto", vmin=0, vmax=max(int(cm.max()), 1))
    labels = [FAMILY_ZH[f] for f in FAMILIES]
    ax.set_xticks(range(len(FAMILIES)))
    ax.set_yticks(range(len(FAMILIES)))
    ax.set_xticklabels(labels, rotation=20, ha="right", color="#ECEAE4", fontsize=9.5)
    ax.set_yticklabels(labels, color="#ECEAE4", fontsize=9.5)
    ax.set_xlabel("模型预测主导音色族 (Predicted)", color="#A2A8B8", fontsize=10, labelpad=8)
    ax.set_ylabel("网络乐评基准音色族 (Web-Review Ground Truth)", color="#A2A8B8", fontsize=10, labelpad=8)
    ax.set_title(title, color="#ECEAE4", fontsize=12.5, fontweight="bold", pad=22)
    fig.text(0.5, 0.915, subtitle, ha="center", color="#D99A4E", fontsize=9.5)

    for sp in ax.spines.values():
        sp.set_color("#343742")
    for i in range(len(FAMILIES)):
        for j in range(len(FAMILIES)):
            val = int(cm[i, j])
            txt_color = "#1B1C22" if val > cm.max() * 0.48 else ("#ECEAE4" if val > 0 else "#5A6070")
            ax.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=12, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#A2A8B8", labelsize=8.5)
    plt.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def evaluate(tag: str = "before") -> dict:
    gt_path = Path(__file__).resolve().parent / "web_review_ground_truth.json"
    gt_items = json.loads(gt_path.read_text(encoding="utf-8"))
    outputs_root = BACKEND_ROOT / "data" / "outputs" / "eight_styles"

    y_true: List[str] = []
    y_pred: List[str] = []
    rows = []
    exact_hits = 0
    consensus_hits = 0
    voicing_hits = 0
    cm = np.zeros((len(FAMILIES), len(FAMILIES)), dtype=int)

    for item in gt_items:
        af = _find_analysis_file(outputs_root, item["song_key"])
        if af is None:
            print(f"[warn] Missing analysis_result.json for {item['song_key']}")
            continue
        data = json.loads(af.read_text(encoding="utf-8"))
        pred_fam, pred_anchor, fam_share = _dominant_prediction(data)

        # Also inspect dominant predicted amp voicing
        voicing_dur: Dict[str, float] = defaultdict(float)
        for seg in data.get("segments", []):
            dur = max(0.1, float(seg["end_sec"]) - float(seg["start_sec"]))
            voicing_dur[seg["signal_chain"]["amp"]["voicing"]] += dur
        pred_voicing = max(voicing_dur.items(), key=lambda kv: kv[1])[0] if voicing_dur else ""

        true_fam = item["expected_primary_family"]
        acc_fams = item["acceptable_families"]
        exp_voicings = item["expected_amp_voicings"]

        y_true.append(true_fam)
        y_pred.append(pred_fam)

        i_t = FAMILIES.index(true_fam)
        i_p = FAMILIES.index(pred_fam)
        cm[i_t, i_p] += 1

        is_exact = pred_fam == true_fam
        # Consensus hit: predicted dominant family is acceptable OR an acceptable family has >=35% share
        is_consensus = (pred_fam in acc_fams) or any(fam_share.get(f, 0.0) >= 0.35 for f in acc_fams)
        is_voicing_ok = pred_voicing in exp_voicings

        exact_hits += int(is_exact)
        consensus_hits += int(is_consensus)
        voicing_hits += int(is_voicing_ok)

        rows.append(
            {
                "artist_song": item["artist_song"],
                "true_family": true_fam,
                "pred_family": pred_fam,
                "pred_anchor": pred_anchor,
                "pred_voicing": pred_voicing,
                "fam_share": fam_share,
                "exact_ok": is_exact,
                "consensus_ok": is_consensus,
                "voicing_ok": is_voicing_ok,
                "review_summary_zh": item["review_summary_zh"],
            }
        )

    n = max(len(y_true), 1)
    exact_acc = round(exact_hits / n, 4)
    consensus_acc = round(consensus_hits / n, 4)
    voicing_acc = round(voicing_hits / n, 4)
    macro_f1, per_cls = _compute_macro_f1(y_true, y_pred, FAMILIES)

    out_dir = BACKEND_ROOT / "eval" / "outputs"
    out_png = out_dir / f"web_review_confusion_{tag}.png"
    save_confusion_heatmap(
        cm,
        title=f"网络乐评真实曲库混淆矩阵（{tag.upper()} · {n} 首跨风格实测）",
        subtitle=f"主类 Top-1: {exact_acc*100:.1f}%  |  乐评共识容差: {consensus_acc*100:.1f}%  |  Macro-F1: {macro_f1*100:.1f}%  |  箱头大类一致率: {voicing_acc*100:.1f}%",
        out_png=out_png,
    )

    summary = {
        "tag": tag,
        "n_songs": n,
        "exact_top1_acc": exact_acc,
        "consensus_acc": consensus_acc,
        "voicing_acc": voicing_acc,
        "macro_f1": macro_f1,
        "per_class": per_cls,
        "confusion_matrix": {
            FAMILIES[i]: {FAMILIES[j]: int(cm[i, j]) for j in range(len(FAMILIES))}
            for i in range(len(FAMILIES))
        },
        "rows": rows,
        "png_path": str(out_png),
    }
    (out_dir / f"web_review_eval_{tag}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n=== WEB-REVIEW EVALUATION ({tag.upper()}) | {n} REAL SONGS ===")
    print(f"  Exact Primary Family Top-1 : {exact_acc*100:.1f}% ({exact_hits}/{n})")
    print(f"  Review-Consensus Acceptable: {consensus_acc*100:.1f}% ({consensus_hits}/{n})")
    print(f"  Amp Voicing Family Match   : {voicing_acc*100:.1f}% ({voicing_hits}/{n})")
    print(f"  Macro-F1 (5 Tone Families) : {macro_f1*100:.1f}%")
    print("\nConfusion Matrix (rows=True, cols=Pred):")
    header = "True \\ Pred".ljust(17) + " ".join(f[:10].rjust(11) for f in FAMILIES)
    print("  " + header)
    for i, f in enumerate(FAMILIES):
        vals = " ".join(str(int(cm[i, j])).rjust(11) for j in range(len(FAMILIES)))
        print("  " + f.ljust(17) + vals)

    print("\nMisclassified Songs (Exact Primary != Pred):")
    for r in rows:
        if not r["exact_ok"]:
            mark = "[CONSENSUS]" if r["consensus_ok"] else "[MISS]     "
            print(
                f"  {mark} {r['artist_song'][:38]:38s} | True={r['true_family']:15s} Pred={r['pred_family']:15s} ({r['pred_anchor']})"
            )
    print(f"\nSaved heatmap -> {out_png}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="before")
    args = parser.parse_args()
    evaluate(args.tag)
