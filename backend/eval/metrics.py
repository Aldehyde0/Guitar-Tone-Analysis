from __future__ import annotations

from typing import Dict, List, Tuple

import librosa
import numpy as np

from app.schemas.tone import SignalChainRecipe
from app.tone_db.synthetic_bank import render_archetype_audio


def anchor_to_family(anchor_id: str) -> str:
    if anchor_id in (
        "fender_glassy_clean",
        "funk_tight_comp_clean",
        "jazz_warm_neck_clean",
        "jrock_warm_ballad_clean",
        "vintage_tremolo_surf",
    ):
        return "clean"
    if anchor_id in ("chorus_80s_dream_clean", "ambient_dotted8_clean"):
        return "ambient_fx"
    if anchor_id in (
        "blues_edge_of_breakup",
        "jrock_mild_overdrive",
        "vox_indie_jrock_crunch",
        "british_classic_rock_crunch",
        "ts_boosted_rock_rhythm",
    ):
        return "crunch_rock"
    if anchor_id in ("modern_high_gain_tight", "scooped_mid_thrash_metal", "shoegaze_wall_fuzz"):
        return "high_gain_metal"
    if anchor_id in ("singing_lead_solo_delay", "smooth_neck_liquid_solo"):
        return "lead_solo"
    return "crunch_rock"


def recipe_to_pedalboard_cfg(recipe: SignalChainRecipe) -> Dict[str, float]:
    """Translate a predicted Canonical SignalChainRecipe into a Pedalboard render config for closed-loop re-synthesis."""
    cfg: Dict[str, float] = {}
    if recipe.compressor.enabled and recipe.compressor.amount > 0.5:
        cfg["comp_db"] = -12.0 - recipe.compressor.amount * 2.0
        cfg["comp_ratio"] = 2.0 + recipe.compressor.amount * 0.75

    drive_db = recipe.amp.gain * 3.7
    if recipe.boost.enabled:
        drive_db += recipe.boost.drive * 1.4 + 3.0
        if recipe.boost.type == "mid_boost_ts":
            cfg["low_cut_hz"] = 155.0
            cfg["mid_boost_db"] = 4.5
        elif recipe.boost.type == "klon_style":
            cfg["low_cut_hz"] = 125.0
            cfg["mid_boost_db"] = 2.8

    cfg["drive_db"] = float(np.clip(drive_db, 0.0, 40.0))
    cfg["bass_db"] = (recipe.amp.bass - 5.0) * 1.4
    cfg["mid_db"] = (recipe.amp.mid - 5.0) * 1.5
    cfg["treble_db"] = (recipe.amp.treble - 5.0) * 1.4
    cfg["cab_lp"] = 4700.0 + (recipe.amp.treble - 5.0) * 180.0

    if recipe.modulation.enabled and recipe.modulation.type == "chorus":
        cfg["chorus"] = 0.50
    if recipe.modulation.enabled and recipe.modulation.type == "tremolo":
        cfg["tremolo_hz"] = recipe.modulation.rate_hz or 5.2
    if recipe.delay.enabled and recipe.delay.time_ms:
        cfg["delay_s"] = recipe.delay.time_ms / 1000.0
        cfg["delay_mix"] = float(np.clip(recipe.delay.mix / 11.0, 0.12, 0.48))
    if recipe.reverb.enabled and recipe.reverb.mix > 0.5:
        cfg["reverb"] = float(np.clip(recipe.reverb.mix / 12.0, 0.08, 0.48))
    return cfg


def compute_closed_loop_acoustic_metrics(
    clean_di_mono: np.ndarray,
    gt_guitar_stereo: np.ndarray,
    predicted_recipe: SignalChainRecipe,
    sr: int = 44100,
) -> Dict[str, float]:
    """
    Closed-Loop Re-Synthesis Verification:
    Render the exact same clean DI through the predicted recipe and measure perceptual audio distance
    against the ground-truth cross-engine rendered guitar audio!
    """
    di_stereo = np.stack([clean_di_mono, clean_di_mono], axis=0).astype(np.float32)
    cfg = recipe_to_pedalboard_cfg(predicted_recipe)
    resyn_stereo = render_archetype_audio(di_stereo, sr, cfg)

    y_gt = np.mean(gt_guitar_stereo, axis=0).astype(np.float32)
    y_hat = np.mean(resyn_stereo, axis=0).astype(np.float32)
    n = min(len(y_gt), len(y_hat))
    y_gt = y_gt[:n]
    y_hat = y_hat[:n]

    # RMS align both signals to 0 dB reference so we measure timbre/EQ/dynamics, not playback volume
    y_gt = y_gt / (float(np.sqrt(np.mean(y_gt**2))) + 1e-8)
    y_hat = y_hat / (float(np.sqrt(np.mean(y_hat**2))) + 1e-8)

    # 1. Log-Mel Spectral Distance (LSD, dB) across guitar band 80Hz - 7kHz
    mel_gt = librosa.feature.melspectrogram(y=y_gt, sr=sr, n_fft=2048, hop_length=512, n_mels=64, fmin=80, fmax=7000)
    mel_hat = librosa.feature.melspectrogram(y=y_hat, sr=sr, n_fft=2048, hop_length=512, n_mels=64, fmin=80, fmax=7000)
    db_gt = 10.0 * np.log10(np.maximum(mel_gt, 1e-9))
    db_hat = 10.0 * np.log10(np.maximum(mel_hat, 1e-9))
    # Mean spectral envelope difference (LTAS Log-Mel LSD) + frame-wise Log-Mel LSD
    ltas_lsd_db = float(np.sqrt(np.mean((np.mean(db_gt, axis=1) - np.mean(db_hat, axis=1)) ** 2)))
    frame_lsd_db = float(np.mean(np.sqrt(np.mean((db_gt - db_hat) ** 2, axis=0))))

    # 2. Multi-Resolution STFT Log-Magnitude Loss
    mr_losses = []
    for n_fft in (512, 1024, 2048):
        S_gt = np.abs(librosa.stft(y_gt, n_fft=n_fft, hop_length=n_fft // 4))
        S_hat = np.abs(librosa.stft(y_hat, n_fft=n_fft, hop_length=n_fft // 4))
        mr_losses.append(float(np.mean(np.abs(np.log(S_gt + 1e-5) - np.log(S_hat + 1e-5)))))
    mr_stft_loss = float(np.mean(mr_losses))

    # 3. Dynamic Crest Factor Error (dB)
    cf_gt = 20.0 * np.log10(float(np.percentile(np.abs(y_gt), 99.5)) / (float(np.sqrt(np.mean(y_gt**2))) + 1e-8))
    cf_hat = 20.0 * np.log10(float(np.percentile(np.abs(y_hat), 99.5)) / (float(np.sqrt(np.mean(y_hat**2))) + 1e-8))
    crest_err_db = abs(cf_gt - cf_hat)

    # 4. Composite Perceptual Tone Similarity (0-100%)
    sim_pct = float(
        np.clip(
            100.0 * np.exp(-(ltas_lsd_db / 14.0 + mr_stft_loss / 3.2 + crest_err_db / 12.0) / 3.0),
            0.0,
            100.0,
        )
    )
    return {
        "ltas_lsd_db": round(ltas_lsd_db, 2),
        "frame_lsd_db": round(frame_lsd_db, 2),
        "mr_stft_loss": round(mr_stft_loss, 3),
        "crest_err_db": round(crest_err_db, 2),
        "acoustic_sim_pct": round(sim_pct, 1),
    }


def boundary_f1(
    true_cuts: List[float], pred_cuts: List[float], tolerance_sec: float = 2.0
) -> Tuple[float, float, float]:
    """Compute Precision, Recall, F1 of detected tone change boundaries within tolerance."""
    if not true_cuts and not pred_cuts:
        return 1.0, 1.0, 1.0
    if not true_cuts or not pred_cuts:
        return 0.0, 0.0, 0.0

    matched_pred = set()
    tp = 0
    for tc in true_cuts:
        best_j = None
        best_err = tolerance_sec + 1.0
        for j, pc in enumerate(pred_cuts):
            if j in matched_pred:
                continue
            err = abs(pc - tc)
            if err <= tolerance_sec and err < best_err:
                best_err = err
                best_j = j
        if best_j is not None:
            matched_pred.add(best_j)
            tp += 1

    prec = tp / len(pred_cuts)
    rec = tp / len(true_cuts)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def binary_f1(y_true: List[bool], y_pred: List[bool]) -> Tuple[float, float, float]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a and b)
    fp = sum(1 for a, b in zip(y_true, y_pred) if (not a) and b)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a and (not b))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 3), round(rec, 3), round(f1, 3)
