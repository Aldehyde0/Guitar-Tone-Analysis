from __future__ import annotations

from typing import Dict, Optional, Tuple

import librosa
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, find_peaks

from app.schemas.tone import DSPFeatures


def _band_energy_db(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    mask = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(mask):
        return -80.0
    power = float(np.mean(psd[mask]))
    return 10.0 * np.log10(max(power, 1e-12))


def compute_active_mask(
    y_mono: np.ndarray,
    sr: int,
    frame_length: int = 2048,
    hop_length: int = 512,
    rel_threshold_db: float = -30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Active Guitar Gate: keep frames containing actual guitar signal, filter silence/bleed."""
    rms = librosa.feature.rms(y=y_mono, frame_length=frame_length, hop_length=hop_length)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    if rms_db.size == 0:
        return np.zeros(0, dtype=bool), rms_db

    ref_db = float(np.percentile(rms_db, 95))
    if ref_db < -60.0:
        return np.zeros_like(rms_db, dtype=bool), rms_db

    raw_mask = rms_db >= max(ref_db + rel_threshold_db, -58.0)
    # Smooth brief gaps (~150ms) so arpeggios/staccato don't fragment
    smooth_frames = max(3, int(round(0.15 * sr / hop_length)) | 1)
    active_mask = median_filter(raw_mask.astype(np.uint8), size=smooth_frames).astype(bool)
    if not np.any(active_mask):
        active_mask = raw_mask
    return active_mask, rms_db


def _estimate_sustain_decay(y_mono: np.ndarray, sr: int, onset_frames: np.ndarray, hop_length: int) -> float:
    """Estimate post-onset energy decay rate in dB/sec (closer to 0 = longer sustain)."""
    if len(onset_frames) == 0:
        return -12.0

    rms = librosa.feature.rms(y=y_mono, frame_length=1024, hop_length=hop_length)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    slopes = []
    win_start = max(1, int(round(0.08 * sr / hop_length)))
    win_end = max(win_start + 3, int(round(0.45 * sr / hop_length)))
    times = np.arange(win_end - win_start) * (hop_length / sr)

    for idx, onset in enumerate(onset_frames[:40]):
        s = int(onset) + win_start
        e = int(onset) + win_end
        if idx + 1 < len(onset_frames):
            next_onset = int(onset_frames[idx + 1]) - 1
            e = min(e, next_onset)
        if e - s < 4 or e >= len(rms_db):
            continue
        seg = rms_db[s:e]
        t_local = np.arange(len(seg)) * (hop_length / sr)
        slope = float(np.polyfit(t_local, seg, 1)[0])
        if -60.0 < slope < 10.0:
            slopes.append(slope)

    return float(np.median(slopes)) if slopes else -12.0


def _estimate_crest_and_attack(
    y_mono: np.ndarray, sr: int, onset_samples: np.ndarray
) -> Tuple[float, float, float]:
    """Compute local Crest Factor (dB), attack sharpness, and onset peak IQR (dB)."""
    if len(onset_samples) == 0:
        rms = float(np.sqrt(np.mean(y_mono**2))) + 1e-8
        peak = float(np.max(np.abs(y_mono))) + 1e-8
        return float(20.0 * np.log10(peak / rms)), 0.5, 4.0

    crest_vals = []
    attack_slopes = []
    peak_dbs = []
    win_len = int(0.18 * sr)
    atk_len = int(0.015 * sr)
    pre_len = int(0.005 * sr)

    for pos in onset_samples[:60]:
        s = max(0, int(pos) - pre_len)
        e = min(len(y_mono), s + win_len)
        if e - s < int(0.04 * sr):
            continue
        chunk = y_mono[s:e]
        peak = float(np.max(np.abs(chunk)))
        rms = float(np.sqrt(np.mean(chunk**2)))
        if peak < 1e-4 or rms < 1e-5:
            continue
        crest_vals.append(20.0 * np.log10(peak / rms))
        peak_dbs.append(20.0 * np.log10(peak))

        # Attack sharpness: ratio of peak in first 15ms vs mean abs in 15-80ms body
        atk_chunk = chunk[: min(len(chunk), atk_len + pre_len)]
        body_chunk = chunk[min(len(chunk), atk_len + pre_len) : min(len(chunk), int(0.08 * sr))]
        if len(body_chunk) > 10:
            atk_ratio = float(np.max(np.abs(atk_chunk))) / (float(np.sqrt(np.mean(body_chunk**2))) + 1e-6)
            attack_slopes.append(min(atk_ratio / 6.0, 2.0))

    crest_med = float(np.median(crest_vals)) if crest_vals else 12.0
    attack_med = float(np.median(attack_slopes)) if attack_slopes else 0.5
    if len(peak_dbs) >= 4:
        q75, q25 = np.percentile(peak_dbs, [75, 25])
        iqr_db = float(q75 - q25)
    else:
        iqr_db = 4.0

    return crest_med, attack_med, iqr_db


def _estimate_reverb_rt60(y_mono: np.ndarray, sr: int, hop_length: int = 512) -> float:
    """Estimate reverb tail duration (RT60 proxy) from phrase drop-offs."""
    rms = librosa.feature.rms(y=y_mono, frame_length=1024, hop_length=hop_length)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    if len(rms_db) < 20:
        return 0.4

    ref_db = float(np.percentile(rms_db, 90))
    # Find points where signal drops cleanly from loud to quiet
    decay_times = []
    step_sec = hop_length / sr
    max_look = int(1.5 / step_sec)

    i = 2
    while i < len(rms_db) - 10:
        if rms_db[i] > ref_db - 8.0 and rms_db[i + 1] < rms_db[i] - 1.0:
            # Track monotonic-ish downward envelope
            end_j = min(len(rms_db), i + max_look)
            seg = rms_db[i:end_j]
            # Stop if a new louder onset happens
            diffs = np.diff(seg)
            rebound = np.where(diffs > 3.5)[0]
            if len(rebound) > 0:
                seg = seg[: rebound[0] + 1]
            if len(seg) >= 6 and (seg[0] - seg[-1]) >= 10.0:
                t_arr = np.arange(len(seg)) * step_sec
                slope = float(np.polyfit(t_arr, seg, 1)[0])
                if slope < -4.0:
                    rt60 = float(np.clip(-60.0 / slope, 0.15, 6.0))
                    decay_times.append(rt60)
                    i += len(seg)
                    continue
        i += 1

    if not decay_times:
        return 0.5
    return float(np.clip(np.median(decay_times), 0.15, 5.0))


def _estimate_delay(
    y_mono: np.ndarray, sr: int, bpm: float, hop_length: int = 512
) -> Tuple[bool, Optional[float], Optional[str], float]:
    """
    Detect rhythmic delay echoes via onset-envelope autocorrelation.
    Distinguishes true decaying echoes from steady rhythmic picking (equal-amplitude hits).
    """
    onset_env = librosa.onset.onset_strength(y=y_mono, sr=sr, hop_length=hop_length)
    if len(onset_env) < 30 or float(np.std(onset_env)) < 1e-5:
        return False, None, None, 0.0

    env_norm = onset_env - np.mean(onset_env)
    ac = np.correlate(env_norm, env_norm, mode="full")[len(env_norm) - 1 :]
    if ac[0] <= 1e-9:
        return False, None, None, 0.0
    ac = ac / ac[0]

    step_ms = (hop_length / sr) * 1000.0
    beat_ms = 60000.0 / max(bpm, 40.0)

    # Check if signal is steady equal-volume 8th-note or quarter-note strumming:
    # In steady strumming, ac(beat_ms) and ac(2*beat_ms) are nearly identical (no decay).
    def _ac_at(ms: float) -> float:
        idx = int(round(ms / step_ms))
        if idx < 2 or idx >= len(ac) - 2:
            return 0.0
        return float(np.max(ac[idx - 2 : idx + 3]))

    # Priority 1: Dotted-8th (0.75 * beat) — strongest, cleanest guitar delay signature!
    d8_ms = beat_ms * 0.75
    if 160.0 <= d8_ms <= 720.0:
        r1 = _ac_at(d8_ms)
        r2 = _ac_at(d8_ms * 2.0)
        # True dotted-8th delay shows a distinct peak at 0.75*beat
        # (and is NOT just an artifact of 16th-note picking where 0.25*beat is huge)
        r_16th = _ac_at(beat_ms * 0.25)
        if r1 >= 0.26 and r1 > r_16th * 0.9:
            conf = float(np.clip(r1 + (0.2 if r2 >= 0.14 else 0.0), 0.0, 1.0))
            return True, round(d8_ms, 1), "dotted_8th", round(conf, 3)

    # Priority 2: Slapback (95-155 ms) — short single echo that decays rapidly
    min_slap = max(2, int(round(95.0 / step_ms)))
    max_slap = min(len(ac) - 3, int(round(155.0 / step_ms)))
    if max_slap > min_slap + 2:
        slap_slice = ac[min_slap:max_slap]
        slap_idx = min_slap + int(np.argmax(slap_slice))
        slap_val = float(ac[slap_idx])
        slap_ms = slap_idx * step_ms
        # Reject if slap_ms is just the 16th-note picking grid
        if slap_val >= 0.38 and abs(slap_ms - beat_ms * 0.25) / max(beat_ms * 0.25, 1.0) > 0.12:
            if _ac_at(slap_ms * 2.0) < slap_val * 0.78:
                return True, round(slap_ms, 1), "slapback", round(float(np.clip(slap_val, 0.0, 1.0)), 3)

    # Priority 3: Quarter-note delay ONLY when sparse picking shows decaying echo
    # (steady strumming has ac(beat) ~ ac(2*beat) ~ 0.9+; true sparse echo decays!)
    rq1 = _ac_at(beat_ms)
    rq2 = _ac_at(beat_ms * 2.0)
    r_half = _ac_at(beat_ms * 0.5)
    if 280.0 <= beat_ms <= 700.0 and rq1 >= 0.35 and r_half < 0.25 and (0.12 <= rq2 <= rq1 * 0.78):
        return True, round(beat_ms, 1), "quarter", round(float(np.clip(rq1, 0.0, 1.0)), 3)

    return False, None, None, round(float(max(_ac_at(d8_ms), rq1)), 3)


def _estimate_modulation(
    y_stereo: np.ndarray, sr: int, bpm: float = 120.0, onset_rate_hz: float = 0.0
) -> Tuple[Optional[float], float]:
    """Detect Tremolo (AM 2.5-10Hz, excluding rhythmic picking rates) and Chorus score."""
    y_mono = np.mean(y_stereo, axis=0)
    # 1. Tremolo via RMS envelope FFT — exclude picking rhythm & beat harmonics
    hop = 256
    env = librosa.feature.rms(y=y_mono, frame_length=1024, hop_length=hop)[0]
    env_sr = sr / hop
    tremolo_hz: Optional[float] = None
    if len(env) > 64:
        env_ac = env - np.mean(env)
        spec = np.abs(np.fft.rfft(env_ac * np.hanning(len(env_ac))))
        freqs = np.fft.rfftfreq(len(env_ac), d=1.0 / env_sr)
        band = (freqs >= 3.2) & (freqs <= 10.0)
        if np.any(band):
            band_spec = spec[band]
            band_freqs = freqs[band]
            peak_idx = int(np.argmax(band_spec))
            peak_val = float(band_spec[peak_idx])
            med_val = float(np.median(band_spec)) + 1e-8
            cand_hz = float(band_freqs[peak_idx])

            # Check if cand_hz is simply a rhythmic picking frequency (beat/2, beat, 2*beat, or onset_rate)
            beat_hz = max(bpm, 40.0) / 60.0
            rhythm_freqs = [
                beat_hz * m for m in (1.0, 1.5, 2.0, 3.0, 4.0)
            ] + [onset_rate_hz * m for m in (0.5, 1.0, 2.0) if onset_rate_hz > 0.3]
            is_rhythm_locked = any(
                abs(cand_hz - rf) / max(rf, 0.5) < 0.10 for rf in rhythm_freqs
            )

            # Real tremolo creates a strong narrowband sinusoidal AM peak not locked to picking
            if peak_val / med_val > 9.5 and not is_rhythm_locked:
                tremolo_hz = round(cand_hz, 2)

    # 2. Chorus / Stereo Modulation proxy: mid-high stereo decorrelation
    chorus_score = 0.0
    if y_stereo.shape[0] == 2:
        b, a = butter(2, [400.0 / (sr / 2), 4000.0 / (sr / 2)], btype="band")
        l_bp = filtfilt(b, a, y_stereo[0])
        r_bp = filtfilt(b, a, y_stereo[1])
        denom = float(np.linalg.norm(l_bp) * np.linalg.norm(r_bp)) + 1e-9
        corr = float(np.dot(l_bp, r_bp) / denom)
        chorus_score = float(np.clip(1.0 - max(corr, 0.0), 0.0, 1.0))

    return tremolo_hz, round(chorus_score, 3)


def _estimate_stereo_width(y_stereo: np.ndarray) -> float:
    if y_stereo.shape[0] < 2:
        return 0.0
    l_ch, r_ch = y_stereo[0], y_stereo[1]
    denom = float(np.linalg.norm(l_ch) * np.linalg.norm(r_ch)) + 1e-9
    corr = float(np.dot(l_ch, r_ch) / denom)
    return round(float(np.clip(1.0 - max(corr, 0.0), 0.0, 1.0)), 3)


def _highpass_bleed_filter(y: np.ndarray, sr: int, cutoff_hz: float = 95.0) -> np.ndarray:
    """Gently remove sub-95Hz bass/kick Demucs bleed before guitar DSP analysis."""
    if y.shape[-1] < 64:
        return y
    b, a = butter(3, cutoff_hz / (sr / 2.0), btype="high")
    return filtfilt(b, a, y, axis=-1).astype(np.float32)


def extract_segment_dsp_features(
    y_stereo: np.ndarray,
    sr: int,
    bpm: float = 120.0,
) -> DSPFeatures:
    """
    Extract multi-dimensional physical DSP features for an electric guitar segment.
    Expects y_stereo of shape (2, n_samples) or (1, n_samples).
    """
    if y_stereo.ndim == 1:
        y_stereo = np.stack([y_stereo, y_stereo], axis=0)
    y_stereo = _highpass_bleed_filter(y_stereo.astype(np.float32), sr, cutoff_hz=95.0)
    y_mono = np.mean(y_stereo, axis=0).astype(np.float32)

    frame_length = 2048
    hop_length = 512
    active_mask, rms_db_frames = compute_active_mask(
        y_mono, sr, frame_length=frame_length, hop_length=hop_length
    )
    active_ratio = float(np.mean(active_mask)) if active_mask.size > 0 else 0.0
    active_rms_db = (
        float(np.median(rms_db_frames[active_mask])) if np.any(active_mask) else -60.0
    )

    # STFT power spectrum on active frames
    S = np.abs(librosa.stft(y_mono, n_fft=frame_length, hop_length=hop_length))
    S_power = S**2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=frame_length)

    if np.any(active_mask) and len(active_mask) == S_power.shape[1]:
        S_act = S[:, active_mask]
        P_act = S_power[:, active_mask]
    else:
        S_act = S
        P_act = S_power

    # 1. LTAS 5-band zero-centered EQ profile
    psd_mean = np.mean(P_act, axis=1)
    raw_bands = {
        "low_80_250": _band_energy_db(freqs, psd_mean, 80.0, 250.0),
        "low_mid_250_700": _band_energy_db(freqs, psd_mean, 250.0, 700.0),
        "high_mid_700_2000": _band_energy_db(freqs, psd_mean, 700.0, 2000.0),
        "high_2000_5000": _band_energy_db(freqs, psd_mean, 2000.0, 5000.0),
        "presence_5000_8000": _band_energy_db(freqs, psd_mean, 5000.0, 8000.0),
    }
    # Normalize around guitar core bands (80Hz - 5kHz)
    core_mean = float(
        np.mean(
            [
                raw_bands["low_80_250"],
                raw_bands["low_mid_250_700"],
                raw_bands["high_mid_700_2000"],
                raw_bands["high_2000_5000"],
            ]
        )
    )
    ltas_bands_db = {k: round(v - core_mean, 2) for k, v in raw_bands.items()}

    # Boost-sensitive band ratios (clamped to prevent silence-floor division outliers)
    e_700_1400 = _band_energy_db(freqs, psd_mean, 700.0, 1400.0)
    e_300_600 = _band_energy_db(freqs, psd_mean, 300.0, 600.0)
    e_80_160 = _band_energy_db(freqs, psd_mean, 80.0, 160.0)
    e_250_1200 = _band_energy_db(freqs, psd_mean, 250.0, 1200.0)
    mid_hump_ratio_db = round(float(np.clip(e_700_1400 - e_300_600, -12.0, 12.0)), 2)
    low_tightness_db = round(float(np.clip(e_80_160 - e_250_1200, -18.0, 12.0)), 2)

    # 2. Distortion / Gain indicators
    contrast = librosa.feature.spectral_contrast(
        S=S_act, sr=sr, fmin=100.0, n_bands=6
    )
    contrast_mean = float(np.median(contrast))
    # Bands 2,3,4 roughly cover 400Hz - 3.2kHz where clipping fills harmonic valleys
    contrast_midhigh = float(np.median(contrast[2:5, :]))

    mh_mask = (freqs >= 1000.0) & (freqs <= 5000.0)
    P_mh = np.maximum(P_act[mh_mask, :], 1e-12)
    geom_mean = np.exp(np.mean(np.log(P_mh), axis=0))
    arith_mean = np.mean(P_mh, axis=0)
    sfm_midhigh = float(np.median(geom_mean / np.maximum(arith_mean, 1e-12)))

    # 3. Onsets -> Crest Factor, Attack, Sustain Decay, Waveform Clipping Kurtosis
    onset_frames = librosa.onset.onset_detect(
        y=y_mono, sr=sr, hop_length=hop_length, backtrack=True
    )
    onset_samples = librosa.frames_to_samples(onset_frames, hop_length=hop_length)
    crest_factor_db, attack_slope, onset_peak_iqr = _estimate_crest_and_attack(
        y_mono, sr, onset_samples
    )
    sustain_decay = _estimate_sustain_decay(y_mono, sr, onset_frames, hop_length)

    # Time-domain waveform clipping indicator (works for BOTH chords AND monophonic lead solos!)
    # Clipped/saturated waves flatten peaks -> low excess kurtosis & low Crest Factor + softened attack
    from scipy.stats import kurtosis

    active_samples_mask = np.repeat(active_mask, hop_length)[: len(y_mono)]
    if len(active_samples_mask) < len(y_mono):
        active_samples_mask = np.pad(active_samples_mask, (0, len(y_mono) - len(active_samples_mask)))
    y_act = y_mono[active_samples_mask] if np.any(active_samples_mask) else y_mono
    if len(y_act) > 1024:
        # Compute median excess kurtosis across 50ms windows so note silence doesn't inflate kurtosis
        w_len = int(0.05 * sr)
        n_w = min(80, len(y_act) // w_len)
        k_vals = []
        for wi in range(n_w):
            seg_w = y_act[wi * w_len : (wi + 1) * w_len]
            if float(np.std(seg_w)) > 1e-4:
                k_vals.append(float(kurtosis(seg_w, fisher=True)))
        med_kurt = float(np.median(k_vals)) if k_vals else 1.5
    else:
        med_kurt = 1.5

    # 4. Pitch register (median f0) for EQ & monophonic-lead distortion compensation
    try:
        y_pitch = y_mono[: min(len(y_mono), sr * 12)]
        f0 = librosa.yin(y_pitch, fmin=75.0, fmax=1350.0, sr=sr, frame_length=2048, hop_length=512)
        valid_f0 = f0[(f0 > 78.0) & (f0 < 1300.0)]
        median_f0 = float(np.median(valid_f0)) if len(valid_f0) > 0 else 220.0
    except Exception:
        median_f0 = 220.0

    # Composite Gain Score (0..10):
    # - Spectral contrast & flatness are the primary harmonic-distortion indicators.
    # - Soft fingerpicking/ballad strumming naturally has a low onset_attack_slope,
    #   so do NOT let low attack_slope inflate clean high-contrast acoustic/ballad passages!
    c_term = np.clip((21.5 - contrast_midhigh) / 10.5, 0.0, 1.0)
    sfm_term = np.clip((np.log10(max(sfm_midhigh, 1e-5)) + 2.5) / 1.9, 0.0, 1.0)
    crest_clip_term = np.clip((11.8 - crest_factor_db) / 7.0, 0.0, 1.0)
    attack_clip_term = np.clip((0.55 - attack_slope) / 0.35, 0.0, 1.0)
    kurt_clip_term = np.clip((1.0 - med_kurt) / 2.2, 0.0, 1.0)

    if median_f0 >= 260.0 and crest_factor_db <= 8.8 and attack_slope <= 0.42 and contrast_midhigh < 18.2:
        # High-register monophonic saturated solo: rely more on time-domain clipping
        gain_score = float(
            np.clip(
                10.0
                * (
                    0.12 * c_term
                    + 0.12 * sfm_term
                    + 0.40 * crest_clip_term
                    + 0.20 * attack_clip_term
                    + 0.16 * kurt_clip_term
                ),
                0.0,
                10.0,
            )
        )
    else:
        gain_score = float(
            np.clip(
                10.0
                * (
                    0.34 * c_term
                    + 0.22 * sfm_term
                    + 0.26 * crest_clip_term
                    + 0.06 * attack_clip_term
                    + 0.12 * kurt_clip_term
                ),
                0.0,
                10.0,
            )
        )

    # Clean harmonic ceiling: unmistakably clean harmonic valleys (even with gentle soft picking
    # like Neo-Soul or ballads) must never be inflated into Rock Crunch or Liquid Solo.
    if contrast_midhigh >= 19.2 and sfm_midhigh < 0.032:
        gain_score = min(gain_score, 3.2)

    # 5. Reverb, Delay, Stereo Width, Modulation
    rt60_proxy = _estimate_reverb_rt60(y_mono, sr, hop_length=hop_length)
    stereo_width = _estimate_stereo_width(y_stereo)
    delay_det, delay_ms, delay_sub, delay_conf = _estimate_delay(y_mono, sr, bpm, hop_length=hop_length)
    onset_rate_hz = len(onset_frames) / max(len(y_mono) / sr, 0.5)
    tremolo_hz, chorus_score = _estimate_modulation(
        y_stereo, sr, bpm=bpm, onset_rate_hz=onset_rate_hz
    )

    return DSPFeatures(
        active_ratio=round(active_ratio, 3),
        rms_db=round(active_rms_db, 2),
        crest_factor_db=round(crest_factor_db, 2),
        onset_attack_slope=round(attack_slope, 3),
        onset_peak_iqr_db=round(onset_peak_iqr, 2),
        spectral_contrast_mean=round(contrast_mean, 2),
        spectral_contrast_midhigh=round(contrast_midhigh, 2),
        spectral_flatness_midhigh=round(sfm_midhigh, 5),
        sustain_decay_db_per_sec=round(sustain_decay, 2),
        gain_score=round(gain_score, 2),
        ltas_bands_db=ltas_bands_db,
        mid_hump_ratio_db=mid_hump_ratio_db,
        low_tightness_db=low_tightness_db,
        median_f0_hz=round(median_f0, 1),
        rt60_proxy_sec=round(rt60_proxy, 2),
        stereo_width=stereo_width,
        delay_detected=delay_det,
        delay_ms=delay_ms,
        delay_subdivision=delay_sub,
        delay_confidence=delay_conf,
        tremolo_hz=tremolo_hz,
        chorus_score=chorus_score,
    )


def compute_frame_observability_curves(
    y_mono: np.ndarray, sr: int, step_sec: float = 0.5, win_sec: float = 1.5
) -> Dict[str, np.ndarray]:
    """Compute time-aligned diagnostic curves for visualization and manual DSP tuning."""
    duration = len(y_mono) / sr
    times = np.arange(0.0, max(duration - 0.1, 0.1), step_sec)
    rms_curve = []
    gain_curve = []
    crest_curve = []
    mid_hump_curve = []

    half_win = int(0.5 * win_sec * sr)
    for t in times:
        center = int(t * sr)
        s = max(0, center - half_win)
        e = min(len(y_mono), center + half_win)
        chunk = y_mono[s:e]
        if len(chunk) < 2048:
            rms_curve.append(-60.0)
            gain_curve.append(0.0)
            crest_curve.append(12.0)
            mid_hump_curve.append(0.0)
            continue

        rms = float(np.sqrt(np.mean(chunk**2))) + 1e-8
        peak = float(np.max(np.abs(chunk))) + 1e-8
        rms_db = 20.0 * np.log10(rms)
        rms_curve.append(rms_db)
        crest_curve.append(20.0 * np.log10(peak / rms))

        if rms_db < -50.0:
            gain_curve.append(0.0)
            mid_hump_curve.append(0.0)
            continue

        S = np.abs(librosa.stft(chunk, n_fft=2048, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        psd = np.mean(S**2, axis=1)
        contrast = librosa.feature.spectral_contrast(S=S, sr=sr, fmin=100.0, n_bands=6)
        c_mh = float(np.median(contrast[2:5, :]))

        mh_mask = (freqs >= 1000.0) & (freqs <= 5000.0)
        P_mh = np.maximum((S**2)[mh_mask, :], 1e-12)
        sfm = float(np.median(np.exp(np.mean(np.log(P_mh), axis=0)) / np.mean(P_mh, axis=0)))

        g_proxy = 10.0 * (
            0.35 * np.clip((22.0 - c_mh) / 11.0, 0.0, 1.0)
            + 0.25 * np.clip((np.log10(max(sfm, 1e-5)) + 2.6) / 2.0, 0.0, 1.0)
            + 0.40 * np.clip((12.5 - (20.0 * np.log10(peak / rms))) / 7.5, 0.0, 1.0)
        )
        gain_curve.append(float(np.clip(g_proxy, 0.0, 10.0)))
        mid_hump_curve.append(
            _band_energy_db(freqs, psd, 700.0, 1400.0) - _band_energy_db(freqs, psd, 300.0, 600.0)
        )

    return {
        "times": times,
        "rms_db": np.array(rms_curve, dtype=np.float32),
        "gain_proxy": np.array(gain_curve, dtype=np.float32),
        "crest_db": np.array(crest_curve, dtype=np.float32),
        "mid_hump_db": np.array(mid_hump_curve, dtype=np.float32),
    }
