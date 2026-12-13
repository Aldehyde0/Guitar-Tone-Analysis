from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import librosa
import numpy as np
import soundfile as sf
from pedalboard import (
    Chorus,
    Compressor,
    Convolution,
    Delay,
    Distortion,
    Gain,
    HighShelfFilter,
    HighpassFilter,
    Limiter,
    LowShelfFilter,
    LowpassFilter,
    PeakFilter,
    Pedalboard,
    Reverb,
)
from pydantic import BaseModel, Field

from app.tone_db.synthetic_bank import _resolve_default_cab_ir

DI_CLIPS_DIR = Path(__file__).resolve().parents[2] / "data" / "di_clips"

RiffStyle = Literal[
    "arpeggio_and_chords",
    "clean_funk",
    "blues_crunch",
    "rock_riff",
    "metal_chug",
    "lead_solo",
    "song_guitar",
]

PickupPos = Literal["neck", "neck_middle", "middle", "bridge_middle", "bridge"]

AmpVoicing = Literal[
    "american_clean",
    "british_chime",
    "british_crunch",
    "modern_high_gain",
    "fuzz_stack",
    "jazz_solid_state",
]


class TonePreviewRequest(BaseModel):
    riff_style: RiffStyle = "arpeggio_and_chords"
    result_id: Optional[str] = None
    segment_start_sec: Optional[float] = None
    segment_end_sec: Optional[float] = None
    pickup_position: PickupPos = "bridge"
    guitar_volume: float = Field(10.0, ge=0.0, le=10.0)
    guitar_tone: float = Field(8.5, ge=0.0, le=10.0)
    comp_enabled: bool = False
    comp_amount: float = Field(0.0, ge=0.0, le=10.0)
    boost_enabled: bool = False
    boost_type: Optional[Literal["clean_boost", "mid_boost_ts", "treble_boost", "klon_style"]] = "mid_boost_ts"
    boost_drive: float = Field(2.5, ge=0.0, le=10.0)
    boost_level: float = Field(7.5, ge=0.0, le=10.0)
    amp_voicing: AmpVoicing = "american_clean"
    amp_gain: float = Field(4.0, ge=0.0, le=10.0)
    bass: float = Field(5.0, ge=0.0, le=10.0)
    mid: float = Field(5.0, ge=0.0, le=10.0)
    treble: float = Field(5.0, ge=0.0, le=10.0)
    chorus_enabled: bool = False
    delay_enabled: bool = False
    delay_ms: float = Field(375.0, ge=80.0, le=800.0)
    delay_mix: float = Field(3.0, ge=0.0, le=10.0)
    reverb_enabled: bool = True
    reverb_mix: float = Field(2.5, ge=0.0, le=10.0)


def _ks_pluck(
    rng: np.random.Generator,
    sr: int,
    freq_hz: float,
    dur_s: float,
    amp: float,
    decay: float = 0.9965,
    pick_bright: float = 0.82,
    palm_mute: bool = False,
    vibrato_hz: float = 0.0,
) -> np.ndarray:
    """Rich harmonic physical-modeled DI electric guitar string pluck.

    Preserves crisp upper harmonics (up to ~8 kHz) so pickup selectors, tone pots,
    overdrive harmonics, and 3-band amp EQ produce unmistakably authentic audible changes.
    """
    n_samp = max(64, int(sr * dur_s))
    delay = max(2, int(round(sr / freq_hz)))

    # Harmonic-rich pick excitation: crisp noise burst + subtle saw-like string displacement
    noise = rng.uniform(-1.0, 1.0, delay).astype(np.float32)
    saw = np.linspace(-0.45, 0.45, delay, dtype=np.float32)
    buf = noise * pick_bright + saw * (1.0 - pick_bright * 0.5)
    buf -= float(np.mean(buf))

    # Gentle pick-position comb shaping (adds authentic electric guitar string character)
    comb_shift = max(1, delay // 5)
    buf = buf - 0.35 * np.roll(buf, comb_shift)

    if palm_mute:
        decay = min(decay, 0.962)
        buf = np.convolve(buf, np.array([0.22, 0.56, 0.22], dtype=np.float32), mode="same")

    # One-pole weighted averaging inside Karplus-Strong loop: higher `alpha` keeps bright harmonics alive
    alpha = 0.30 if not palm_mute else 0.50
    out = np.zeros(n_samp, dtype=np.float32)
    idx = 0
    for i in range(n_samp):
        val = buf[idx]
        out[i] = val
        nxt = buf[(idx + 1) % delay]
        buf[idx] = decay * ((1.0 - alpha) * val + alpha * nxt)
        idx = (idx + 1) % delay

    # Subtle pick transient click on first 4ms (essential for Funk / Comp / Bridge bite!)
    click_n = min(int(sr * 0.004), n_samp)
    if click_n > 8:
        click = rng.uniform(-0.35, 0.35, click_n).astype(np.float32) * np.linspace(1.0, 0.0, click_n, dtype=np.float32)
        out[:click_n] += click * (0.55 if not palm_mute else 0.85)

    # Optional subtle vibrato (for Lead Solo sustained notes)
    if vibrato_hz > 0.1 and n_samp > int(sr * 0.25):
        t = np.arange(n_samp, dtype=np.float32) / sr
        env = np.clip((t - 0.14) / 0.22, 0.0, 1.0)
        mod = np.arange(n_samp, dtype=np.float32) + env * 5.5 * np.sin(2.0 * np.pi * vibrato_hz * t)
        mod = np.clip(mod, 0, n_samp - 1)
        out = np.interp(mod, np.arange(n_samp, dtype=np.float32), out).astype(np.float32)

    fade = int(min(sr * 0.025, n_samp // 4))
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    peak = float(np.max(np.abs(out))) + 1e-8
    return (out / peak * amp).astype(np.float32)


@lru_cache(maxsize=12)
def _get_cached_di(riff_style: str) -> np.ndarray:
    """Load real human-recorded Fender Telecaster studio DI clips (44.1 kHz stereo)."""
    sr = 44100
    real_wav = DI_CLIPS_DIR / f"{riff_style}.wav"
    if real_wav.exists():
        y, file_sr = sf.read(str(real_wav), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr).astype(np.float32)
        peak = float(np.max(np.abs(y))) + 1e-8
        y = (y / peak * 0.78).astype(np.float32)
        return np.stack([y, y], axis=0)

    # Fallback only if real DI WAV asset is missing on disk
    seed_map = {
        "arpeggio_and_chords": 42,
        "clean_funk": 9,
        "blues_crunch": 33,
        "rock_riff": 17,
        "metal_chug": 55,
        "lead_solo": 29,
    }
    rng = np.random.default_rng(seed_map.get(riff_style, 42))

    # Each tuple: (start_sec, freq_hz, dur_sec, amp, palm_mute, vibrato_hz)
    if riff_style == "arpeggio_and_chords":
        dur_s = 4.6
        events = [
            # Em9 arpeggio (clean ringing open chord)
            (0.04, 82.41, 1.35, 0.56, False, 0.0),
            (0.28, 123.47, 1.15, 0.48, False, 0.0),
            (0.52, 164.81, 1.10, 0.50, False, 0.0),
            (0.76, 196.00, 1.05, 0.46, False, 0.0),
            (1.00, 246.94, 1.05, 0.48, False, 0.0),
            (1.24, 369.99, 1.15, 0.46, False, 0.0),
            # Cadd9 arpeggio
            (1.62, 130.81, 1.10, 0.54, False, 0.0),
            (1.86, 164.81, 0.95, 0.46, False, 0.0),
            (2.10, 196.00, 0.95, 0.46, False, 0.0),
            (2.34, 293.66, 0.95, 0.48, False, 0.0),
            # Strummed G -> D chords
            (2.74, 98.00, 0.85, 0.56, False, 0.0),
            (2.755, 146.83, 0.85, 0.48, False, 0.0),
            (2.77, 196.00, 0.85, 0.46, False, 0.0),
            (2.785, 246.94, 0.85, 0.44, False, 0.0),
            (2.80, 392.00, 0.85, 0.40, False, 0.0),
            (3.52, 146.83, 1.00, 0.54, False, 0.0),
            (3.535, 220.00, 1.00, 0.48, False, 0.0),
            (3.55, 293.66, 1.00, 0.46, False, 0.0),
            (3.565, 369.99, 1.00, 0.44, False, 0.0),
        ]
    elif riff_style == "clean_funk":
        dur_s = 4.2
        events = [
            # Crisp 16th-note Em9 / A13 funk skanks + tight muted scratches
            (0.04, 196.00, 0.18, 0.54, False, 0.0), (0.05, 246.94, 0.18, 0.50, False, 0.0), (0.06, 369.99, 0.18, 0.48, False, 0.0),
            (0.28, 196.00, 0.09, 0.34, True, 0.0),  (0.29, 293.66, 0.09, 0.32, True, 0.0),
            (0.44, 196.00, 0.22, 0.58, False, 0.0), (0.45, 246.94, 0.22, 0.52, False, 0.0), (0.46, 329.63, 0.22, 0.48, False, 0.0),
            (0.76, 164.81, 0.10, 0.34, True, 0.0),  (0.92, 164.81, 0.10, 0.36, True, 0.0),
            (1.12, 220.00, 0.24, 0.56, False, 0.0), (1.13, 277.18, 0.24, 0.50, False, 0.0), (1.14, 329.63, 0.24, 0.48, False, 0.0), (1.15, 392.00, 0.24, 0.44, False, 0.0),
            (1.52, 220.00, 0.10, 0.34, True, 0.0),
            (1.74, 196.00, 0.20, 0.54, False, 0.0), (1.75, 246.94, 0.20, 0.50, False, 0.0), (1.76, 369.99, 0.20, 0.46, False, 0.0),
            (2.08, 196.00, 0.28, 0.58, False, 0.0), (2.09, 293.66, 0.28, 0.52, False, 0.0), (2.10, 392.00, 0.28, 0.48, False, 0.0),
            (2.54, 164.81, 0.10, 0.35, True, 0.0),  (2.70, 220.00, 0.10, 0.35, True, 0.0),
            (2.90, 220.00, 0.30, 0.56, False, 0.0), (2.91, 277.18, 0.30, 0.52, False, 0.0), (2.92, 369.99, 0.30, 0.48, False, 0.0),
            (3.38, 196.00, 0.55, 0.56, False, 0.0), (3.39, 246.94, 0.55, 0.50, False, 0.0), (3.40, 329.63, 0.55, 0.46, False, 0.0),
        ]
    elif riff_style == "blues_crunch":
        dur_s = 4.4
        events = [
            # Classic A7 Texas blues shuffle + expressive double-stops
            (0.05, 110.00, 0.42, 0.56, False, 0.0), (0.06, 164.81, 0.42, 0.48, False, 0.0),
            (0.45, 110.00, 0.25, 0.52, False, 0.0), (0.46, 185.00, 0.25, 0.46, False, 0.0),
            (0.76, 196.00, 0.32, 0.54, False, 0.0), (1.06, 220.00, 0.42, 0.58, False, 4.8),
            (1.52, 261.63, 0.32, 0.54, False, 0.0), (1.53, 329.63, 0.32, 0.46, False, 0.0),
            (1.88, 293.66, 0.45, 0.58, False, 5.2), (1.89, 369.99, 0.45, 0.48, False, 5.2),
            (2.40, 220.00, 0.30, 0.54, False, 0.0),
            (2.74, 196.00, 0.28, 0.52, False, 0.0),
            (3.04, 164.81, 0.35, 0.54, False, 0.0),
            (3.42, 110.00, 0.85, 0.60, False, 0.0), (3.435, 164.81, 0.85, 0.50, False, 0.0), (3.45, 220.00, 0.85, 0.46, False, 0.0), (3.465, 277.18, 0.85, 0.44, False, 0.0),
        ]
    elif riff_style == "rock_riff":
        dur_s = 4.4
        events = [
            # Classic E5 - G5 - A5 - B5 rock power chord progression
            (0.04, 82.41, 0.52, 0.60, False, 0.0), (0.05, 123.47, 0.52, 0.54, False, 0.0), (0.06, 164.81, 0.52, 0.46, False, 0.0),
            (0.56, 82.41, 0.22, 0.52, True, 0.0),  (0.57, 123.47, 0.22, 0.46, True, 0.0),
            (0.84, 98.00, 0.55, 0.60, False, 0.0), (0.85, 146.83, 0.55, 0.54, False, 0.0), (0.86, 196.00, 0.55, 0.46, False, 0.0),
            (1.42, 110.00, 0.65, 0.60, False, 0.0), (1.43, 164.81, 0.65, 0.54, False, 0.0), (1.44, 220.00, 0.65, 0.46, False, 0.0),
            (2.14, 82.41, 0.42, 0.58, False, 0.0), (2.15, 123.47, 0.42, 0.52, False, 0.0), (2.16, 164.81, 0.42, 0.44, False, 0.0),
            (2.60, 123.47, 0.46, 0.58, False, 0.0), (2.61, 185.00, 0.46, 0.52, False, 0.0), (2.62, 246.94, 0.46, 0.44, False, 0.0),
            (3.12, 110.00, 0.46, 0.58, False, 0.0), (3.13, 164.81, 0.46, 0.52, False, 0.0), (3.14, 220.00, 0.46, 0.44, False, 0.0),
            (3.62, 82.41, 0.72, 0.62, False, 0.0), (3.63, 123.47, 0.72, 0.55, False, 0.0), (3.64, 164.81, 0.72, 0.48, False, 0.0),
        ]
    elif riff_style == "metal_chug":
        dur_s = 4.2
        events = [
            # Tight palm-muted low-E gallops + open F5 / G5 accents
            (0.04, 82.41, 0.14, 0.64, True, 0.0), (0.18, 82.41, 0.12, 0.56, True, 0.0), (0.29, 82.41, 0.12, 0.58, True, 0.0),
            (0.44, 82.41, 0.14, 0.64, True, 0.0), (0.58, 82.41, 0.12, 0.56, True, 0.0), (0.69, 82.41, 0.12, 0.58, True, 0.0),
            (0.86, 87.31, 0.36, 0.66, False, 0.0), (0.87, 130.81, 0.36, 0.58, False, 0.0), (0.88, 174.61, 0.36, 0.48, False, 0.0),
            (1.28, 82.41, 0.14, 0.64, True, 0.0), (1.42, 82.41, 0.12, 0.56, True, 0.0), (1.53, 82.41, 0.12, 0.58, True, 0.0),
            (1.70, 98.00, 0.34, 0.66, False, 0.0), (1.71, 146.83, 0.34, 0.58, False, 0.0), (1.72, 196.00, 0.34, 0.48, False, 0.0),
            (2.12, 82.41, 0.14, 0.64, True, 0.0), (2.26, 82.41, 0.12, 0.56, True, 0.0), (2.37, 82.41, 0.12, 0.58, True, 0.0),
            (2.54, 110.00, 0.32, 0.64, False, 0.0), (2.55, 164.81, 0.32, 0.56, False, 0.0),
            (2.92, 98.00, 0.28, 0.64, False, 0.0),  (2.93, 146.83, 0.28, 0.56, False, 0.0),
            (3.26, 87.31, 0.28, 0.64, False, 0.0),  (3.27, 130.81, 0.28, 0.56, False, 0.0),
            (3.58, 82.41, 0.58, 0.68, False, 0.0),  (3.59, 123.47, 0.58, 0.58, False, 0.0), (3.60, 164.81, 0.58, 0.50, False, 0.0),
        ]
    else:  # lead_solo
        dur_s = 4.6
        events = [
            # High-register expressive melodic lead with vibrato (E minor pentatonic / Dorian)
            (0.06, 329.63, 0.62, 0.62, False, 4.5),
            (0.64, 392.00, 0.48, 0.60, False, 0.0),
            (1.10, 440.00, 0.72, 0.64, False, 5.2),
            (1.80, 493.88, 0.50, 0.62, False, 0.0),
            (2.28, 587.33, 0.85, 0.66, False, 5.5),
            (3.12, 659.25, 1.35, 0.66, False, 5.8),
        ]

    n = int(sr * dur_s)
    y = np.zeros(n, dtype=np.float32)
    for s_t, f_hz, d_s, amp, pm, vib in events:
        s = int(s_t * sr)
        note = _ks_pluck(rng, sr, f_hz, d_s, amp, palm_mute=pm, vibrato_hz=vib)
        e = min(n, s + len(note))
        y[s:e] += note[: e - s]

    peak = float(np.max(np.abs(y))) + 1e-8
    y = (y / peak * 0.78).astype(np.float32)
    return np.stack([y, y], axis=0)


def _load_song_guitar_excerpt(
    guitar_stem_path: Path, start_sec: float, end_sec: float, sr: int = 44100, max_sec: float = 8.5
) -> np.ndarray:
    """Load a clean <=8.5s excerpt of the analyzed song's Demucs-separated guitar stem."""
    info = sf.info(str(guitar_stem_path))
    file_sr = info.samplerate
    s0 = max(0, int(max(0.0, start_sec) * file_sr))
    dur_s = min(max_sec, max(3.0, (end_sec - start_sec) if end_sec > start_sec else max_sec))
    frames = min(max(file_sr, int(dur_s * file_sr)), max(1, info.frames - s0))
    y, _ = sf.read(str(guitar_stem_path), start=s0, frames=frames, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr).astype(np.float32)
    peak = float(np.max(np.abs(y))) + 1e-8
    y = (y / peak * 0.72).astype(np.float32)
    fi = min(int(sr * 0.025), len(y) // 8)
    fo = min(int(sr * 0.08), len(y) // 4)
    if fi > 1:
        y[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        y[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return np.stack([y, y], axis=0)


def render_preview_wav_bytes(
    req: TonePreviewRequest,
    song_guitar_path: Optional[Path] = None,
) -> bytes:
    """Render a responsive, physically faithful virtual pedalboard preview WAV in memory.

    Every single parameter — pickup switch (neck/bridge/in-between), guitar vol/tone,
    compressor, boost type/drive/level, amp voicing/gain, post-cab 3-band EQ, chorus,
    delay, and reverb — produces immediate, unmistakable tonal changes.
    """
    sr = 44100
    if req.riff_style == "song_guitar" and song_guitar_path is not None and song_guitar_path.exists():
        di = _load_song_guitar_excerpt(
            song_guitar_path,
            req.segment_start_sec or 0.0,
            req.segment_end_sec or 8.5,
            sr=sr,
        )
    else:
        fallback_style = "arpeggio_and_chords" if req.riff_style == "song_guitar" else req.riff_style
        di = _get_cached_di(fallback_style)

    # Fixed +1.15s ring-out tail across all states so Delay/Reverb ring cleanly AND live loop swap stays in sync!
    tail_samples = int(sr * 1.15)
    di_padded = np.pad(di, ((0, 0), (0, tail_samples)), mode="constant").astype(np.float32)

    chain: list = []

    # 1. GUITAR PICKUP VOICING (authentic Neck vs Bridge vs Dual-Coil Comb Notch!)
    if req.pickup_position == "neck":
        # Warm woody low-mid fullness, soft pick attack, rolled-off treble
        chain.append(Gain(gain_db=-1.5))
        chain.append(LowShelfFilter(cutoff_frequency_hz=260.0, gain_db=6.0))
        chain.append(PeakFilter(cutoff_frequency_hz=520.0, gain_db=3.0, q=0.8))
        chain.append(HighShelfFilter(cutoff_frequency_hz=2400.0, gain_db=-8.5))
        chain.append(LowpassFilter(cutoff_frequency_hz=3300.0))
    elif req.pickup_position == "neck_middle":
        # Strat Pos-4 glassy quack (dual-coil comb notch around 950 Hz + chime)
        chain.append(Gain(gain_db=-1.0))
        chain.append(LowShelfFilter(cutoff_frequency_hz=220.0, gain_db=2.0))
        chain.append(PeakFilter(cutoff_frequency_hz=950.0, gain_db=-7.5, q=1.5))
        chain.append(PeakFilter(cutoff_frequency_hz=2900.0, gain_db=4.0, q=1.1))
    elif req.pickup_position == "middle":
        # Neck + Bridge combined: balanced body + hollow glassy shimmer
        chain.append(LowShelfFilter(cutoff_frequency_hz=220.0, gain_db=1.5))
        chain.append(PeakFilter(cutoff_frequency_hz=1350.0, gain_db=-5.5, q=1.4))
        chain.append(HighShelfFilter(cutoff_frequency_hz=3100.0, gain_db=3.0))
    elif req.pickup_position == "bridge_middle":
        # Strat Pos-2 snappy funk bite
        chain.append(Gain(gain_db=0.5))
        chain.append(LowShelfFilter(cutoff_frequency_hz=190.0, gain_db=-3.0))
        chain.append(PeakFilter(cutoff_frequency_hz=1500.0, gain_db=-6.5, q=1.6))
        chain.append(HighShelfFilter(cutoff_frequency_hz=2800.0, gain_db=5.5))
    else:  # bridge
        # Tight punchy bass, aggressive upper-mid bite, hotter output pushing the amp
        chain.append(Gain(gain_db=2.8))
        chain.append(HighpassFilter(cutoff_frequency_hz=95.0))
        chain.append(LowShelfFilter(cutoff_frequency_hz=190.0, gain_db=-4.0))
        chain.append(PeakFilter(cutoff_frequency_hz=2300.0, gain_db=6.0, q=1.0))
        chain.append(HighShelfFilter(cutoff_frequency_hz=3600.0, gain_db=5.0))

    # Passive Guitar Volume (rolls back input into amp -> dynamic cleanup!) & Tone Pot RC Rolloff
    vol_norm = float(np.clip(req.guitar_volume / 10.0, 0.05, 1.0))
    vol_db = float(20.0 * np.log10(vol_norm))
    if abs(vol_db) > 0.2:
        chain.append(Gain(gain_db=max(-26.0, vol_db)))
    if req.guitar_tone < 9.8:
        # Exponential RC tone capacitor sweep: Tone=0 -> 480 Hz (warm jazz/woman tone), Tone=10 -> wide open
        tone_hz = float(480.0 * ((9200.0 / 480.0) ** (req.guitar_tone / 10.0)))
        chain.append(LowpassFilter(cutoff_frequency_hz=tone_hz))
        if req.guitar_tone < 7.5:
            shelf_cut = -((7.5 - req.guitar_tone) / 7.5) * 11.0
            chain.append(HighShelfFilter(cutoff_frequency_hz=1800.0, gain_db=shelf_cut))

    # 2. COMPRESSOR (fast Dyna-Comp/optical transient clamp + audible sustain makeup)
    if req.comp_enabled and req.comp_amount > 0.1:
        amt = float(req.comp_amount)
        chain.append(
            Compressor(
                threshold_db=-14.0 - amt * 2.2,
                ratio=2.5 + amt * 1.15,
                attack_ms=max(0.2, 2.0 - amt * 0.18),
                release_ms=75.0 + amt * 14.0,
            )
        )
        chain.append(Limiter(threshold_db=-6.0 - amt * 1.4, release_ms=45.0))
        chain.append(Gain(gain_db=amt * 1.35))

    # 3. BOOST / OVERDRIVE PEDAL (with working Drive + Level + Type EQ!)
    boost_push_db = 0.0
    if req.boost_enabled:
        b_drive = float(req.boost_drive)
        b_level = float(req.boost_level)
        boost_push_db = (b_level - 4.0) * 1.6 + b_drive * 1.2 + 4.0
        if req.boost_type == "mid_boost_ts":
            chain.append(HighpassFilter(cutoff_frequency_hz=175.0))
            chain.append(PeakFilter(cutoff_frequency_hz=760.0, gain_db=6.5, q=1.15))
            chain.append(LowpassFilter(cutoff_frequency_hz=4800.0))
        elif req.boost_type == "klon_style":
            chain.append(HighpassFilter(cutoff_frequency_hz=125.0))
            chain.append(PeakFilter(cutoff_frequency_hz=1100.0, gain_db=4.8, q=1.0))
        elif req.boost_type == "treble_boost":
            chain.append(HighpassFilter(cutoff_frequency_hz=230.0))
            chain.append(HighShelfFilter(cutoff_frequency_hz=2200.0, gain_db=7.5))
        else:  # clean_boost
            chain.append(Gain(gain_db=3.5))
        if b_drive > 0.3:
            chain.append(Distortion(drive_db=4.0 + b_drive * 2.2))

    # 4. AMP HEAD VOICING + PREAMP GAIN STAGE
    voicing_drive_bias = 0.0
    if req.amp_voicing == "american_clean":
        chain.append(PeakFilter(cutoff_frequency_hz=500.0, gain_db=-3.5, q=0.8))
        chain.append(HighShelfFilter(cutoff_frequency_hz=3200.0, gain_db=3.5))
        voicing_drive_bias = -2.5
    elif req.amp_voicing == "british_chime":
        chain.append(HighpassFilter(cutoff_frequency_hz=115.0))
        chain.append(PeakFilter(cutoff_frequency_hz=1900.0, gain_db=4.5, q=0.9))
        chain.append(HighShelfFilter(cutoff_frequency_hz=3500.0, gain_db=4.0))
        voicing_drive_bias = 0.5
    elif req.amp_voicing == "british_crunch":
        chain.append(PeakFilter(cutoff_frequency_hz=1100.0, gain_db=4.5, q=0.85))
        chain.append(HighShelfFilter(cutoff_frequency_hz=2600.0, gain_db=2.5))
        voicing_drive_bias = 4.0
    elif req.amp_voicing == "modern_high_gain":
        chain.append(HighpassFilter(cutoff_frequency_hz=130.0))
        chain.append(PeakFilter(cutoff_frequency_hz=650.0, gain_db=-4.0, q=0.9))
        chain.append(PeakFilter(cutoff_frequency_hz=2400.0, gain_db=4.5, q=0.9))
        voicing_drive_bias = 9.0
    elif req.amp_voicing == "fuzz_stack":
        chain.append(LowShelfFilter(cutoff_frequency_hz=240.0, gain_db=5.5))
        chain.append(PeakFilter(cutoff_frequency_hz=900.0, gain_db=-3.5, q=0.8))
        voicing_drive_bias = 13.0
    elif req.amp_voicing == "jazz_solid_state":
        chain.append(LowShelfFilter(cutoff_frequency_hz=260.0, gain_db=3.0))
        chain.append(HighShelfFilter(cutoff_frequency_hz=2600.0, gain_db=-4.5))
        voicing_drive_bias = -6.0

    # Non-linear musical Gain curve: Gain=0..2 clean, 3..5 crunch, 6..8 rock, 8.5..10 singing lead/metal
    raw_drive = max(0.0, (req.amp_gain ** 1.25) * 2.55 + voicing_drive_bias + boost_push_db)
    total_drive_db = float(np.clip(raw_drive, 0.0, 48.0))
    if total_drive_db > 1.2:
        if total_drive_db <= 22.0:
            chain.append(Distortion(drive_db=total_drive_db))
        else:
            # Dual-stage cascaded tube preamp clipping for rich harmonic sustain!
            stage1 = total_drive_db * 0.58
            stage2 = total_drive_db * 0.46
            chain.append(Distortion(drive_db=stage1))
            chain.append(PeakFilter(cutoff_frequency_hz=1200.0, gain_db=2.5, q=1.0))
            chain.append(Distortion(drive_db=stage2))

    # 5. REAL 4x12 CABINET IR CONVOLUTION
    cab_ir = _resolve_default_cab_ir()
    if cab_ir is not None:
        chain.append(Convolution(str(cab_ir), mix=1.0))
    else:
        chain.append(PeakFilter(cutoff_frequency_hz=155.0, gain_db=2.5, q=0.9))
        chain.append(LowpassFilter(cutoff_frequency_hz=5200.0))

    # 6. POST-CAB 3-BAND AMP TONE STACK (unmistakable musical sweep on real guitar DI!)
    bass_db = float((req.bass - 5.0) * 3.1)
    mid_db = float((req.mid - 5.0) * 2.6)
    treble_db = float((req.treble - 5.0) * 2.9)
    if abs(bass_db) > 0.1:
        chain.append(LowShelfFilter(cutoff_frequency_hz=235.0, gain_db=bass_db))
        chain.append(PeakFilter(cutoff_frequency_hz=135.0, gain_db=bass_db * 0.45, q=0.75))
    if abs(mid_db) > 0.1:
        chain.append(PeakFilter(cutoff_frequency_hz=820.0, gain_db=mid_db, q=0.85))
    if abs(treble_db) > 0.1:
        chain.append(HighShelfFilter(cutoff_frequency_hz=2050.0, gain_db=treble_db))
    # Presence / dark cabinet rolloff tracks Treble cleanly when turned low
    if req.treble < 5.5:
        lp_hz = float(1050.0 + (req.treble / 5.5) * 4950.0)
        chain.append(LowpassFilter(cutoff_frequency_hz=lp_hz))

    # 7. SPACE & MODULATION FX (Stereo Chorus -> Delay -> Reverb)
    if req.chorus_enabled:
        chain.append(Chorus(rate_hz=1.35, depth=0.65, centre_delay_ms=7.5, feedback=0.18, mix=0.62))
    if req.delay_enabled and req.delay_mix > 0.1:
        d_mix = float(np.clip(req.delay_mix / 14.0 + 0.08, 0.10, 0.65))
        chain.append(Delay(delay_seconds=req.delay_ms / 1000.0, feedback=0.46, mix=d_mix))
    if req.reverb_enabled and req.reverb_mix > 0.1:
        r_wet = float(np.clip(req.reverb_mix / 12.0 + 0.05, 0.06, 0.72))
        chain.append(
            Reverb(
                room_size=min(0.94, 0.30 + r_wet * 0.95),
                damping=0.42,
                wet_level=r_wet,
                dry_level=max(0.45, 1.0 - r_wet * 0.45),
                width=1.0,
            )
        )

    # Gentle safety limiter (preserves dynamic contrast instead of flat RMS squashing!)
    chain.append(Limiter(threshold_db=-1.2, release_ms=60.0))

    board = Pedalboard(chain)
    rendered = board(di_padded, sr)

    # Classic JC-120 / Boss CE-2 wide stereo chorus shimmer (L/R opposite-phase LFO vibrato modulation)
    if req.chorus_enabled:
        n_s = rendered.shape[1]
        t_idx = np.arange(n_s, dtype=np.float32)
        t_sec = t_idx / sr
        mod_l = np.clip(t_idx - (0.008 + 0.0038 * np.sin(2.0 * np.pi * 1.25 * t_sec)) * sr, 0, n_s - 1)
        mod_r = np.clip(t_idx - (0.011 + 0.0038 * np.sin(2.0 * np.pi * 1.25 * t_sec + np.pi)) * sr, 0, n_s - 1)
        wet_l = np.interp(mod_l, t_idx, rendered[0]).astype(np.float32)
        wet_r = np.interp(mod_r, t_idx, rendered[1]).astype(np.float32)
        rendered = np.stack([rendered[0] * 0.68 + wet_l * 0.62, rendered[1] * 0.68 + wet_r * 0.62], axis=0)

    # Normalize gently ONLY to prevent quiet clean clips or harsh clipping while preserving feel
    rms = float(np.sqrt(np.mean(rendered**2))) + 1e-8
    target_rms = 10.0 ** (-14.5 / 20.0)
    # Cap gain compensation so Volume=1 genuinely sounds quieter than Volume=10!
    max_makeup = 4.5 if req.guitar_volume >= 4.0 else max(0.4, req.guitar_volume * 0.9)
    gain_scale = min(max_makeup, target_rms / rms)
    rendered = rendered * gain_scale

    peak = float(np.max(np.abs(rendered))) + 1e-8
    if peak > 0.94:
        rendered = rendered * (0.94 / peak)

    buf = io.BytesIO()
    sf.write(buf, rendered.T.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
