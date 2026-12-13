from __future__ import annotations

from typing import Tuple

import librosa
import numpy as np

from app.schemas.tone import DSPFeatures

_PITCH_CLASSES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Schmuckler major and minor key profiles
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def extract_bpm_and_key(y_mono: np.ndarray, sr: int) -> Tuple[float, np.ndarray, str]:
    """Estimate song BPM, beat times, and musical key hint."""
    tempo, beat_frames = librosa.beat.beat_track(y=y_mono, sr=sr)
    if isinstance(tempo, np.ndarray):
        bpm = float(tempo.item()) if tempo.size == 1 else float(tempo[0])
    else:
        bpm = float(tempo)
    if bpm < 55.0:
        bpm *= 2.0
    elif bpm > 195.0:
        bpm *= 0.5
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # Key estimation via chroma correlation
    chroma = librosa.feature.chroma_cqt(y=y_mono, sr=sr)
    chroma_sum = np.mean(chroma, axis=1)
    if float(np.sum(chroma_sum)) < 1e-6:
        return round(bpm, 1), beat_times, "Unknown"

    best_score = -1e9
    best_key = "C Major"
    for shift in range(12):
        maj_corr = float(np.corrcoef(chroma_sum, np.roll(_MAJOR_PROFILE, shift))[0, 1])
        min_corr = float(np.corrcoef(chroma_sum, np.roll(_MINOR_PROFILE, shift))[0, 1])
        if maj_corr > best_score:
            best_score = maj_corr
            best_key = f"{_PITCH_CLASSES[shift]} Major"
        if min_corr > best_score:
            best_score = min_corr
            best_key = f"{_PITCH_CLASSES[shift]} Minor"

    return round(bpm, 1), beat_times, best_key


def classify_playing_texture(y_seg_mono: np.ndarray, sr: int, dsp: DSPFeatures) -> str:
    """Heuristic playing texture classification to assist tone interpretation."""
    duration = max(len(y_seg_mono) / sr, 0.5)
    onsets = librosa.onset.onset_detect(y=y_seg_mono, sr=sr)
    onset_rate = len(onsets) / duration  # notes/strums per second

    if dsp.rt60_proxy_sec >= 1.8 and dsp.gain_score < 4.5:
        return "氛围铺底 / 空间和弦"
    if dsp.median_f0_hz >= 340.0 and dsp.gain_score >= 4.2:
        return "高把位主音 / Solo"
    if dsp.gain_score >= 5.5 and onset_rate >= 2.2:
        return "强力和弦 / 闷音节奏"
    if dsp.gain_score < 3.5 and dsp.crest_factor_db < 11.5 and onset_rate >= 2.8:
        return "Funk 切音 / 紧凑扫弦"
    if dsp.gain_score < 3.5 and onset_rate < 3.5:
        return "清音分解 / 琶音伴奏"
    if onset_rate >= 3.5:
        return "律动 Riff / 扫弦节奏"
    return "中速和弦 / 旋律织体"
