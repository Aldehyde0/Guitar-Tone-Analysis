from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.audio.decoder import resolve_ffmpeg_executable
from app.tone_db.synthetic_bank import render_archetype_audio


def _pluck_note(sr: int, freq_hz: float, dur_s: float, amp: float, rng: np.random.Generator, brightness: float = 0.994) -> np.ndarray:
    n_samp = int(sr * dur_s)
    delay = max(2, int(round(sr / freq_hz)))
    buf = rng.uniform(-1.0, 1.0, delay).astype(np.float32)
    buf -= np.mean(buf)
    buf = np.convolve(buf, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    out = np.zeros(n_samp, dtype=np.float32)
    idx = 0
    for i in range(n_samp):
        val = buf[idx]
        out[i] = val
        nxt = buf[(idx + 1) % delay]
        buf[idx] = brightness * 0.5 * (val + nxt)
        idx = (idx + 1) % delay
    fade = int(min(sr * 0.03, n_samp // 4))
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out * amp


def _render_section_di(sr: int, dur_s: float, style: str, bpm: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sr * dur_s)
    y = np.zeros(n, dtype=np.float32)
    beat = 60.0 / bpm

    if style == "clean_arpeggio":
        notes = [164.81, 196.00, 246.94, 329.63, 293.66, 246.94, 196.00, 246.94]
        t = 0.0
        i = 0
        while t < dur_s - 0.4:
            freq = notes[i % len(notes)]
            note = _pluck_note(sr, freq, 0.85, 0.45, rng, brightness=0.995)
            s = int(t * sr)
            e = min(n, s + len(note))
            y[s:e] += note[: e - s]
            t += beat * 0.5
            i += 1
    elif style == "crunch_power_chords":
        roots = [82.41, 82.41, 98.00, 110.00]
        t = 0.0
        bar = 0
        while t < dur_s - 0.3:
            root = roots[bar % len(roots)]
            for sub in range(4):
                ts = t + sub * beat * 0.5
                if ts >= dur_s - 0.15:
                    break
                for mult, amp in [(1.0, 0.52), (1.498, 0.44), (2.0, 0.34)]:
                    note = _pluck_note(sr, root * mult, 0.45, amp, rng, brightness=0.993)
                    s = int(ts * sr)
                    e = min(n, s + len(note))
                    y[s:e] += note[: e - s]
            t += beat * 2.0
            bar += 1
    else:  # high_gain_lead
        melody = [329.63, 392.00, 440.00, 493.88, 587.33, 659.25, 587.33, 493.88]
        t = 0.0
        i = 0
        while t < dur_s - 0.6:
            freq = melody[i % len(melody)]
            note = _pluck_note(sr, freq, 1.0, 0.55, rng, brightness=0.996)
            s = int(t * sr)
            e = min(n, s + len(note))
            y[s:e] += note[: e - s]
            t += beat * 1.5  # sparse enough to hear dotted-8th delay tails clearly
            i += 1

    peak = float(np.max(np.abs(y))) + 1e-8
    y = (y / peak * 0.72).astype(np.float32)
    return np.stack([y, y], axis=0)


def _synthesize_drums_and_bass(sr: int, total_dur_s: float, bpm: float) -> np.ndarray:
    """Create a tight rock drum + bass backing track so Demucs truly has a full mix to separate."""
    rng = np.random.default_rng(7)
    n = int(sr * total_dur_s)
    backing = np.zeros(n, dtype=np.float32)
    beat = 60.0 / bpm

    t = 0.0
    step_idx = 0
    while t < total_dur_s - 0.1:
        s = int(t * sr)
        # Kick on beats 0, 2 (in 8th steps: 0, 4)
        if step_idx % 4 == 0:
            dur = int(0.16 * sr)
            tt = np.arange(dur, dtype=np.float32) / sr
            freq = 120.0 * np.exp(-tt * 22.0) + 46.0
            kick = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-tt * 14.0) * 0.48
            e = min(n, s + dur)
            backing[s:e] += kick[: e - s]
        # Snare on beats 1, 3 (in 8th steps: 2, 6)
        if step_idx % 4 == 2:
            dur = int(0.14 * sr)
            tt = np.arange(dur, dtype=np.float32) / sr
            snare = (
                rng.uniform(-1.0, 1.0, dur).astype(np.float32) * np.exp(-tt * 24.0) * 0.28
                + np.sin(2 * np.pi * 190.0 * tt) * np.exp(-tt * 30.0) * 0.22
            )
            e = min(n, s + dur)
            backing[s:e] += snare[: e - s]
        # Hi-hat on every 8th
        dur_hh = int(0.05 * sr)
        tt_hh = np.arange(dur_hh, dtype=np.float32) / sr
        hh = np.diff(rng.uniform(-1.0, 1.0, dur_hh + 1).astype(np.float32)) * np.exp(-tt_hh * 65.0) * 0.10
        e = min(n, s + dur_hh)
        backing[s:e] += hh[: e - s]

        # Simple bass root on quarter notes
        if step_idx % 2 == 0:
            dur_b = int(beat * 0.9 * sr)
            tt_b = np.arange(dur_b, dtype=np.float32) / sr
            bass_f = 41.20 if (step_idx // 8) % 2 == 0 else 49.00
            bass = (
                (0.7 * np.sin(2 * np.pi * bass_f * tt_b) + 0.3 * np.sin(4 * np.pi * bass_f * tt_b))
                * np.exp(-tt_b * 3.0)
                * 0.30
            )
            e = min(n, s + dur_b)
            backing[s:e] += bass[: e - s]

        t += beat * 0.5
        step_idx += 1

    return np.stack([backing, backing], axis=0)


def generate_multi_section_test_mp3(out_dir: Path) -> Path:
    """
    Generate a 30-second 120 BPM full-band MP3 with 3 distinct ground-truth guitar tones:
      0-10s: Funk/Pop Compressed Clean Arpeggio
     10-20s: TS-Boosted Tight Crunchy Rock Power Chords
     20-30s: High-Gain Lead Solo with 375ms Dotted-8th Delay + Reverb
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    bpm = 120.0

    # Section 1: Clean Compressed
    di1 = _render_section_di(sr, 10.0, "clean_arpeggio", bpm, seed=101)
    g1 = render_archetype_audio(
        di1,
        sr,
        {"comp_db": -26, "comp_ratio": 7.0, "drive_db": 1.0, "bass_db": -1.5, "mid_db": -1.5, "treble_db": 4.0, "cab_lp": 5600, "reverb": 0.22},
    )

    # Section 2: TS-Boosted Crunch Rock
    di2 = _render_section_di(sr, 10.0, "crunch_power_chords", bpm, seed=202)
    g2 = render_archetype_audio(
        di2,
        sr,
        {"low_cut_hz": 155.0, "mid_boost_db": 5.0, "drive_db": 24.0, "bass_db": -2.0, "mid_db": 3.5, "treble_db": 2.5, "cab_lp": 4900, "reverb": 0.10},
    )

    # Section 3: High-Gain Solo + Dotted-8th Delay (375ms @ 120 BPM)
    di3 = _render_section_di(sr, 10.0, "high_gain_lead", bpm, seed=303)
    g3 = render_archetype_audio(
        di3,
        sr,
        {"low_cut_hz": 145.0, "mid_boost_db": 5.5, "drive_db": 29.0, "bass_db": -2.0, "mid_db": 4.5, "treble_db": 1.5, "cab_lp": 4600, "delay_s": 0.375, "delay_mix": 0.36, "reverb": 0.30},
    )

    guitar_full = np.concatenate([g1, g2, g3], axis=1)
    backing_full = _synthesize_drums_and_bass(sr, guitar_full.shape[1] / sr, bpm)
    min_len = min(guitar_full.shape[1], backing_full.shape[1])
    mix = guitar_full[:, :min_len] * 0.78 + backing_full[:, :min_len] * 0.52
    peak = float(np.max(np.abs(mix))) + 1e-8
    mix = (mix / peak * 0.92).astype(np.float32)

    wav_path = out_dir / "synthetic_3section_demo.wav"
    mp3_path = out_dir / "synthetic_3section_demo.mp3"
    sf.write(str(wav_path), mix.T, sr, subtype="PCM_16")

    ffmpeg = resolve_ffmpeg_executable()
    subprocess.run(
        [ffmpeg, "-y", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)],
        check=True,
        capture_output=True,
    )
    return mp3_path


if __name__ == "__main__":
    p = generate_multi_section_test_mp3(BACKEND_ROOT / "data" / "samples")
    print(f"Generated synthetic 3-section full-band test MP3: {p}")
