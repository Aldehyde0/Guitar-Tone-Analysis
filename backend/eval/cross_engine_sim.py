from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, filtfilt, sosfilt

from app.audio.decoder import resolve_ffmpeg_executable
from app.tone_db.synthetic_bank import synthesize_clean_di_guitar

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DI_DIR = ASSETS_DIR / "di"
IR_DIR = ASSETS_DIR / "irs"


@dataclass
class SimSectionGroundTruth:
    section_idx: int
    start_sec: float
    end_sec: float
    tone_family: str  # clean | crunch_rock | high_gain_metal | lead_solo | ambient_fx
    scenario_name: str
    # Binary ground truth effects
    comp_on: bool
    boost_on: bool
    delay_on: bool
    reverb_on: bool
    mod_on: bool
    # Continuous ground truth knob targets (0-10 scale)
    gain: float
    bass: float
    mid: float
    treble: float
    delay_ms: Optional[float] = None
    # Internal simulator parameters
    sim_params: Dict[str, float] = field(default_factory=dict)


@dataclass
class SimulatedTrack:
    track_id: str
    mp3_path: Path
    gt_guitar_wav: Path
    clean_di_wav: Path
    bpm: float
    sections: List[SimSectionGroundTruth]


def _biquad_shelf_or_peak(
    y: np.ndarray, sr: int, freq_hz: float, gain_db: float, q: float = 0.85, kind: str = "peak"
) -> np.ndarray:
    """Independent RBJ Audio EQ biquad filter (distinct from Pedalboard)."""
    if abs(gain_db) < 0.05:
        return y
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    if kind == "peak":
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A
    elif kind == "lowshelf":
        sq = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + sq)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) + (A - 1.0) * cos_w0 + sq
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
        a2 = (A + 1.0) + (A - 1.0) * cos_w0 - sq
    else:  # highshelf
        sq = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq

    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfilt(sos, y).astype(np.float32)


def _sim_compressor(y: np.ndarray, sr: int, threshold_db: float, ratio: float) -> np.ndarray:
    """Independent feed-forward RMS envelope compressor."""
    win = max(16, int(0.012 * sr))
    env = np.sqrt(np.convolve(y**2, np.ones(win) / win, mode="same") + 1e-10)
    env_db = 20.0 * np.log10(env + 1e-8)
    over_db = np.maximum(0.0, env_db - threshold_db)
    gain_red_db = over_db * (1.0 - 1.0 / max(ratio, 1.0))
    makeup_db = float(np.percentile(gain_red_db, 75)) * 0.7
    gain_lin = 10.0 ** ((makeup_db - gain_red_db) / 20.0)
    return (y * gain_lin).astype(np.float32)


def _sim_tube_preamp(y: np.ndarray, sr: int, drive_gain: float, asym_bias: float = 0.14) -> np.ndarray:
    """Independent 12AX7 asymmetric dual-triode waveshaper (produces realistic even + odd harmonics)."""
    if drive_gain <= 1.05:
        return y
    # Stage 1: asymmetric triode soft clip
    x1 = y * drive_gain
    s1 = np.tanh(x1 + asym_bias) - np.tanh(asym_bias)
    # Inter-stage coupling HPF (removes DC & tightens mud)
    b, a = butter(1, 65.0 / (sr / 2.0), btype="high")
    s1 = filtfilt(b, a, s1)
    # Stage 2: second triode compression
    g2 = 1.0 + (drive_gain - 1.0) * 0.45
    s2 = np.tanh(s1 * g2 - asym_bias * 0.6) + np.tanh(asym_bias * 0.6)
    return (s2 / (np.max(np.abs(s2)) + 1e-8) * 0.75).astype(np.float32)


def _sim_ts_diode_boost(y: np.ndarray, sr: int, drive: float = 2.5) -> np.ndarray:
    """Independent Tube Screamer style soft-diode clipper with 720Hz pre-highpass & 950Hz mid hump."""
    b, a = butter(1, 160.0 / (sr / 2.0), btype="high")
    x = filtfilt(b, a, y)
    x = _biquad_shelf_or_peak(x, sr, 920.0, gain_db=4.8, q=1.0, kind="peak")
    # Asymmetric arcsinh diode soft clipping
    clipped = np.arcsinh(x * (2.0 + drive * 1.4)) / (2.0 + drive * 0.6)
    return clipped.astype(np.float32)


def _sim_analog_delay(
    y: np.ndarray, sr: int, delay_ms: float, feedback: float = 0.40, mix: float = 0.34
) -> np.ndarray:
    """Independent multi-tap analog delay with progressive low-pass darkening per echo."""
    d_samp = int(round(delay_ms * sr / 1000.0))
    if d_samp <= 0 or d_samp >= len(y):
        return y
    out = y.copy()
    echo = y.copy()
    b, a = butter(2, 3200.0 / (sr / 2.0), btype="low")
    gain = mix
    for tap in range(1, 5):
        shift = d_samp * tap
        if shift >= len(y):
            break
        echo = filtfilt(b, a, echo).astype(np.float32)
        out[shift:] += echo[:-shift] * gain
        gain *= feedback
    return out


def _sim_reverb(y: np.ndarray, sr: int, wet_mix: float, decay_sec: float) -> np.ndarray:
    """Independent synthetic diffuse exponential-noise stereo/mono reverb impulse convolution."""
    rng = np.random.default_rng(77)
    ir_len = int(sr * min(max(decay_sec, 0.25), 2.8))
    t = np.arange(ir_len, dtype=np.float32) / sr
    noise = rng.standard_normal(ir_len).astype(np.float32)
    env = np.exp(-6.91 * t / max(decay_sec, 0.2))
    ir = noise * env
    b, a = butter(2, 4200.0 / (sr / 2.0), btype="low")
    ir = filtfilt(b, a, ir).astype(np.float32)
    ir /= np.sqrt(np.sum(ir**2)) + 1e-8
    wet = fftconvolve(y, ir, mode="full")[: len(y)].astype(np.float32)
    return ((1.0 - wet_mix * 0.3) * y + wet_mix * wet).astype(np.float32)


def load_real_assets(sr: int = 44100) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[Tuple[str, np.ndarray]]]:
    """Load downloaded real Fender Telecaster DI, real hardware TS9 wet audio, and real Cab IR WAVs."""
    di_audio = None
    ts9_audio = None

    di_path = DI_DIR / "telecaster_clean_di.wav"
    if di_path.exists():
        x, s0 = sf.read(str(di_path), dtype="float32")
        if x.ndim > 1:
            x = np.mean(x, axis=1)
        if s0 != sr:
            x = librosa.resample(x, orig_sr=s0, target_sr=sr)
        di_audio = x.astype(np.float32)

    ts9_path = DI_DIR / "telecaster_real_ts9_out.wav"
    if ts9_path.exists():
        x, s0 = sf.read(str(ts9_path), dtype="float32")
        if x.ndim > 1:
            x = np.mean(x, axis=1)
        if s0 != sr:
            x = librosa.resample(x, orig_sr=s0, target_sr=sr)
        ts9_audio = x.astype(np.float32)

    irs: List[Tuple[str, np.ndarray]] = []
    for ir_file in sorted(IR_DIR.glob("*.wav")):
        try:
            ir, s0 = sf.read(str(ir_file), dtype="float32")
            if ir.ndim > 1:
                ir = np.mean(ir, axis=1)
            if s0 != sr:
                ir = librosa.resample(ir, orig_sr=s0, target_sr=sr)
            # Trim to 60ms and energy-normalize
            ir = ir[: min(len(ir), int(0.06 * sr))]
            ir = ir / (np.sqrt(np.sum(ir**2)) + 1e-8)
            irs.append((ir_file.stem, ir.astype(np.float32)))
        except Exception:
            continue

    return di_audio, ts9_audio, irs


def _extract_active_di_slice(
    di_audio: Optional[np.ndarray], sr: int, dur_sec: float, slice_idx: int
) -> np.ndarray:
    """Extract an active 9-second musical slice from the real Fender Telecaster DI recording."""
    n_target = int(sr * dur_sec)
    if di_audio is not None and len(di_audio) > n_target + sr:
        # Find active chunks with strong guitar playing
        hop = int(sr * 2.0)
        candidates = []
        for s in range(0, len(di_audio) - n_target, hop):
            seg = di_audio[s : s + n_target]
            rms = float(np.sqrt(np.mean(seg**2)))
            # Measure active fraction
            act = float(np.mean(np.abs(seg) > 0.012))
            if rms > 0.015 and act > 0.30:
                candidates.append(seg)
        if candidates:
            chosen = candidates[slice_idx % len(candidates)].copy()
            # Normalize clean DI to realistic -18 dBFS RMS
            rms = float(np.sqrt(np.mean(chosen**2))) + 1e-8
            chosen *= (10.0 ** (-18.0 / 20.0)) / rms
            peak = float(np.max(np.abs(chosen))) + 1e-8
            if peak > 0.85:
                chosen *= 0.85 / peak
            return chosen.astype(np.float32)

    # Fallback if real DI wasn't downloaded
    return synthesize_clean_di_guitar(sr=sr, duration_sec=dur_sec, seed=50 + slice_idx)[0]


def _render_cross_engine_section(
    di_mono: np.ndarray,
    real_ts9_mono: Optional[np.ndarray],
    cab_ir: Optional[np.ndarray],
    sr: int,
    gt: SimSectionGroundTruth,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render a section through our independent cross-engine simulator (Real DI + Tube Sim + Real Cab IR)."""
    # Use real hardware Ibanez TS9 recording if available and Boost is on!
    if gt.boost_on and real_ts9_mono is not None and len(real_ts9_mono) == len(di_mono):
        y = real_ts9_mono.copy()
        rms = float(np.sqrt(np.mean(y**2))) + 1e-8
        y *= (10.0 ** (-16.0 / 20.0)) / rms
    else:
        y = di_mono.copy()

    # 1. Compressor
    if gt.comp_on:
        y = _sim_compressor(y, sr, threshold_db=-26.0, ratio=6.5)

    # 2. Boost (if not already using real hardware TS9 recording)
    if gt.boost_on and real_ts9_mono is None:
        y = _sim_ts_diode_boost(y, sr, drive=2.8)

    # 3. Tube Preamp Saturation (mapped from ground-truth Gain 0-10)
    if gt.gain >= 2.5:
        drive_lin = float(1.0 + (gt.gain - 2.0) ** 1.65 * 0.85)
        y = _sim_tube_preamp(y, sr, drive_gain=drive_lin, asym_bias=0.14)

    # 4. Passive 3-Band EQ Tone Stack
    y = _biquad_shelf_or_peak(y, sr, 200.0, (gt.bass - 5.0) * 1.4, q=0.75, kind="lowshelf")
    y = _biquad_shelf_or_peak(y, sr, 850.0, (gt.mid - 5.0) * 1.5, q=0.9, kind="peak")
    y = _biquad_shelf_or_peak(y, sr, 2400.0, (gt.treble - 5.0) * 1.4, q=0.75, kind="highshelf")

    # 5. Real Measured Speaker Cabinet IR Convolution!
    if cab_ir is not None:
        y = fftconvolve(y, cab_ir, mode="full")[: len(y)].astype(np.float32)
    else:
        b, a = butter(3, 4700.0 / (sr / 2.0), btype="low")
        y = filtfilt(b, a, y).astype(np.float32)

    # 6. Modulation (Tremolo or Stereo Chorus)
    stereo = np.stack([y, y], axis=0)
    if gt.mod_on:
        if gt.tone_family == "ambient_fx":
            # Stereo micro-pitch/delay chorus modulation
            t = np.arange(len(y), dtype=np.float32) / sr
            shift_l = (0.008 + 0.003 * np.sin(2.0 * np.pi * 1.1 * t)) * sr
            shift_r = (0.011 + 0.003 * np.cos(2.0 * np.pi * 1.1 * t)) * sr
            idx = np.arange(len(y), dtype=np.float32)
            wet_l = np.interp(np.clip(idx - shift_l, 0, len(y) - 1), idx, y)
            wet_r = np.interp(np.clip(idx - shift_r, 0, len(y) - 1), idx, y)
            stereo = np.stack([0.65 * y + 0.35 * wet_l, 0.65 * y + 0.35 * wet_r], axis=0).astype(np.float32)
        else:
            t = np.arange(len(y), dtype=np.float32) / sr
            lfo = 0.60 + 0.40 * np.sin(2.0 * np.pi * 5.2 * t)
            stereo = stereo * lfo[None, :]

    # 7. Delay
    if gt.delay_on and gt.delay_ms:
        l_d = _sim_analog_delay(stereo[0], sr, gt.delay_ms, feedback=0.40, mix=0.38)
        r_d = _sim_analog_delay(stereo[1], sr, gt.delay_ms * 1.02, feedback=0.38, mix=0.36)
        stereo = np.stack([l_d, r_d], axis=0)

    # 8. Reverb
    if gt.reverb_on:
        wet_m = 0.42 if gt.tone_family == "ambient_fx" else 0.20
        dec = 1.9 if gt.tone_family == "ambient_fx" else 0.85
        stereo = np.stack(
            [_sim_reverb(stereo[0], sr, wet_m, dec), _sim_reverb(stereo[1], sr, wet_m, dec * 1.04)],
            axis=0,
        )

    # RMS-normalize guitar section to realistic -15 dBFS mix level
    rms = float(np.sqrt(np.mean(stereo**2))) + 1e-8
    stereo = stereo * ((10.0 ** (-15.0 / 20.0)) / rms)
    peak = float(np.max(np.abs(stereo))) + 1e-8
    if peak > 0.90:
        stereo *= 0.90 / peak
    return stereo.astype(np.float32)


def _synth_band_backing(sr: int, total_dur: float, bpm: float, seed: int) -> np.ndarray:
    """Realistic stereo rock drums + bass bed with slight timing & groove variation."""
    rng = np.random.default_rng(seed)
    n = int(sr * total_dur)
    bed_l = np.zeros(n, dtype=np.float32)
    bed_r = np.zeros(n, dtype=np.float32)
    beat = 60.0 / bpm
    t = 0.0
    step = 0
    while t < total_dur - 0.15:
        s = int(t * sr)
        if step % 4 == 0:
            dur = int(0.16 * sr)
            tt = np.arange(dur, dtype=np.float32) / sr
            freq = 125.0 * np.exp(-tt * 24.0) + 46.0
            kick = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-tt * 14.0) * 0.46
            e = min(n, s + dur)
            bed_l[s:e] += kick[: e - s]
            bed_r[s:e] += kick[: e - s]
        if step % 4 == 2:
            dur = int(0.14 * sr)
            tt = np.arange(dur, dtype=np.float32) / sr
            snare = (
                rng.uniform(-1.0, 1.0, dur).astype(np.float32) * np.exp(-tt * 22.0) * 0.28
                + np.sin(2.0 * np.pi * 185.0 * tt) * np.exp(-tt * 28.0) * 0.22
            )
            e = min(n, s + dur)
            bed_l[s:e] += snare[: e - s] * 0.95
            bed_r[s:e] += snare[: e - s] * 1.05
        dur_hh = int(0.05 * sr)
        tt_hh = np.arange(dur_hh, dtype=np.float32) / sr
        hh = np.diff(rng.uniform(-1.0, 1.0, dur_hh + 1).astype(np.float32)) * np.exp(-tt_hh * 62.0) * 0.09
        e = min(n, s + dur_hh)
        bed_l[s:e] += hh[: e - s] * 1.2
        bed_r[s:e] += hh[: e - s] * 0.7

        if step % 2 == 0:
            dur_b = int(beat * 0.9 * sr)
            tt_b = np.arange(dur_b, dtype=np.float32) / sr
            f_b = 41.20 if (step // 8) % 2 == 0 else (49.00 if (step // 8) % 4 == 1 else 55.00)
            bass = (0.72 * np.sin(2.0 * np.pi * f_b * tt_b) + 0.28 * np.sin(4.0 * np.pi * f_b * tt_b)) * np.exp(-tt_b * 2.8) * 0.28
            e = min(n, s + dur_b)
            bed_l[s:e] += bass[: e - s]
            bed_r[s:e] += bass[: e - s]
        t += beat * 0.5
        step += 1
    return np.stack([bed_l, bed_r], axis=0)


def build_simulation_suite(out_dir: Path, n_tracks: int = 12) -> Tuple[List[SimulatedTrack], Dict[str, int]]:
    """
    Generate a diverse cross-engine multi-section simulation suite using REAL Telecaster DI
    + REAL hardware TS9 + REAL Speaker Cab IRs + independent tube/EQ physics + full-band MP3 mix.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    di_audio, ts9_audio, irs = load_real_assets(sr=sr)
    ffmpeg = resolve_ffmpeg_executable()

    scenario_templates = [
        # (tone_family, name, comp, boost, delay, reverb, mod, gain, bass, mid, treble, delay_sub)
        ("clean", "美式压缩清音", True, False, False, True, False, 2.0, 5.0, 4.5, 7.0, None),
        ("clean", "Funk强压缩清音", True, False, False, False, False, 1.8, 4.0, 5.5, 7.5, None),
        ("ambient_fx", "附点八分延迟氛围清音", True, False, True, True, True, 2.6, 4.5, 5.5, 7.0, "dotted_8th"),
        ("crunch_rock", "日系摇滚清脆过载", False, False, False, True, False, 5.5, 4.5, 6.2, 7.2, None),
        ("crunch_rock", "TS推子紧实摇滚节奏", False, True, False, True, False, 6.6, 4.5, 6.8, 6.8, None),
        ("high_gain_metal", "现代高增益紧实金属", False, True, False, False, False, 8.2, 5.2, 5.5, 7.4, None),
        ("high_gain_metal", "挖中频重金属节奏", False, False, False, False, False, 8.6, 7.2, 2.5, 8.0, None),
        ("lead_solo", "Boost+延迟主音Solo", False, True, True, True, False, 7.2, 4.5, 7.4, 6.2, "dotted_8th"),
    ]

    rng = np.random.default_rng(2026)
    tracks: List[SimulatedTrack] = []

    for t_idx in range(n_tracks):
        bpm = float(rng.choice([105.0, 118.0, 124.0, 132.0]))
        sec_dur = 10.0
        # Pick 3 distinct tone families per track so segmentation + classification are genuinely tested
        chosen_indices = rng.choice(len(scenario_templates), size=3, replace=False)

        gt_sections: List[SimSectionGroundTruth] = []
        rendered_guitars: List[np.ndarray] = []
        di_slices: List[np.ndarray] = []

        for s_pos, tpl_idx in enumerate(chosen_indices):
            fam, name, comp, boost, delay, rev, mod, g, b, m, tr, d_sub = scenario_templates[int(tpl_idx)]
            # Add small realistic continuous jitter to EQ & Gain
            g_j = round(float(np.clip(g + rng.uniform(-0.4, 0.4), 1.2, 9.2)), 1)
            b_j = round(float(np.clip(b + rng.uniform(-0.6, 0.6), 2.0, 8.5)), 1)
            m_j = round(float(np.clip(m + rng.uniform(-0.6, 0.6), 2.0, 8.5)), 1)
            tr_j = round(float(np.clip(tr + rng.uniform(-0.6, 0.6), 2.5, 8.5)), 1)
            d_ms = round(60000.0 / bpm * 0.75, 1) if (delay and d_sub == "dotted_8th") else None

            gt = SimSectionGroundTruth(
                section_idx=s_pos + 1,
                start_sec=round(s_pos * sec_dur, 2),
                end_sec=round((s_pos + 1) * sec_dur, 2),
                tone_family=fam,
                scenario_name=name,
                comp_on=comp,
                boost_on=boost,
                delay_on=delay,
                reverb_on=rev,
                mod_on=mod,
                gain=g_j,
                bass=b_j,
                mid=m_j,
                treble=tr_j,
                delay_ms=d_ms,
            )
            gt_sections.append(gt)

            slice_id = t_idx * 3 + s_pos
            di_seg = _extract_active_di_slice(di_audio, sr, sec_dur, slice_id)
            ts9_seg = (
                _extract_active_di_slice(ts9_audio, sr, sec_dur, slice_id)
                if (ts9_audio is not None and boost)
                else None
            )
            cab_ir = irs[(t_idx + s_pos) % len(irs)][1] if irs else None
            g_sec = _render_cross_engine_section(di_seg, ts9_seg, cab_ir, sr, gt, rng)
            rendered_guitars.append(g_sec)
            di_slices.append(di_seg)

        guitar_full = np.concatenate(rendered_guitars, axis=1)
        di_full = np.concatenate(di_slices, axis=0)
        backing_full = _synth_band_backing(sr, guitar_full.shape[1] / sr, bpm, seed=900 + t_idx)

        n_min = min(guitar_full.shape[1], backing_full.shape[1])
        guitar_full = guitar_full[:, :n_min]
        backing_full = backing_full[:, :n_min]
        mix = guitar_full * 0.78 + backing_full * 0.48
        peak = float(np.max(np.abs(mix))) + 1e-8
        mix = (mix / peak * 0.92).astype(np.float32)

        tid = f"sim_{t_idx + 1:02d}"
        t_dir = out_dir / tid
        t_dir.mkdir(parents=True, exist_ok=True)
        mix_wav = t_dir / f"{tid}_mix.wav"
        mp3_path = t_dir / f"{tid}_mix.mp3"
        gt_guitar_wav = t_dir / f"{tid}_gt_guitar.wav"
        clean_di_wav = t_dir / f"{tid}_clean_di.wav"

        sf.write(str(mix_wav), mix.T, sr, subtype="PCM_16")
        sf.write(str(gt_guitar_wav), guitar_full.T, sr, subtype="PCM_16")
        sf.write(str(clean_di_wav), di_full, sr, subtype="PCM_16")
        subprocess.run(
            [ffmpeg, "-y", "-i", str(mix_wav), "-b:a", "192k", str(mp3_path)],
            check=True,
            capture_output=True,
        )

        tracks.append(
            SimulatedTrack(
                track_id=tid,
                mp3_path=mp3_path,
                gt_guitar_wav=gt_guitar_wav,
                clean_di_wav=clean_di_wav,
                bpm=bpm,
                sections=gt_sections,
            )
        )

    asset_summary = {
        "real_di_loaded": 1 if di_audio is not None else 0,
        "real_ts9_loaded": 1 if ts9_audio is not None else 0,
        "real_cab_irs_loaded": len(irs),
    }
    return tracks, asset_summary
