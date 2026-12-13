from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import librosa
import numpy as np
import ruptures as rpt
from scipy.signal import find_peaks


@dataclass
class SegmentationResult:
    segments: List[Tuple[float, float]]
    novelty_times: np.ndarray
    novelty_curve: np.ndarray


def _extract_sliding_timbre_matrix(
    y_mono: np.ndarray, sr: int, step_sec: float = 0.5, win_sec: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build pitch-invariant timbre feature sequence for tone change-point detection."""
    duration = len(y_mono) / sr
    times = np.arange(0.0, max(duration, step_sec), step_sec)
    feats = []
    active_flags = []

    half_win = int(0.5 * win_sec * sr)
    global_rms = float(np.sqrt(np.mean(y_mono**2))) + 1e-8

    for t in times:
        center = int(t * sr)
        s = max(0, center - half_win)
        e = min(len(y_mono), center + half_win)
        chunk = y_mono[s:e]
        if len(chunk) < 2048:
            chunk = np.pad(chunk, (0, 2048 - len(chunk)))

        rms = float(np.sqrt(np.mean(chunk**2))) + 1e-8
        peak = float(np.max(np.abs(chunk))) + 1e-8
        is_active = rms > global_rms * 0.08
        active_flags.append(is_active)

        S = np.abs(librosa.stft(chunk, n_fft=2048, hop_length=512))
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(S**2 + 1e-10), sr=sr, n_mfcc=13)
        # Drop MFCC[0] (pure loudness) to emphasize spectral envelope / timbre
        mfcc_mean = np.mean(mfcc[1:, :], axis=1)
        contrast = np.median(
            librosa.feature.spectral_contrast(S=S, sr=sr, fmin=100.0, n_bands=6), axis=1
        )
        flatness = float(np.median(librosa.feature.spectral_flatness(S=S)))
        crest = 20.0 * np.log10(peak / rms)
        rms_db = 20.0 * np.log10(rms)

        vec = np.concatenate(
            [
                mfcc_mean,
                contrast * 1.4,
                np.array([np.log10(max(flatness, 1e-5)) * 2.5, crest * 0.45, rms_db * 0.35]),
            ]
        )
        feats.append(vec)

    X = np.vstack(feats).astype(np.float64)
    # Robust Z-score normalization
    med = np.median(X, axis=0)
    iqr = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
    iqr = np.where(iqr < 1e-5, np.std(X, axis=0) + 1e-5, iqr)
    X_norm = np.clip((X - med) / iqr, -4.0, 4.0)
    return times, X_norm, np.array(active_flags, dtype=bool)


def _compute_gain_jump_curve(y_mono: np.ndarray, sr: int, times: np.ndarray, win_sec: float = 2.0) -> np.ndarray:
    """Compute local gain/energy level curve so Clean <-> Overdrive transitions rank highest."""
    half_win = int(0.5 * win_sec * sr)
    levels = np.zeros(len(times), dtype=np.float64)
    for i, t in enumerate(times):
        center = int(t * sr)
        s = max(0, center - half_win)
        e = min(len(y_mono), center + half_win)
        chunk = y_mono[s:e]
        if len(chunk) < 1024:
            continue
        rms = float(np.sqrt(np.mean(chunk**2))) + 1e-8
        peak = float(np.max(np.abs(chunk))) + 1e-8
        crest = 20.0 * np.log10(peak / rms)
        rms_db = 20.0 * np.log10(rms)
        # Higher RMS + lower Crest = heavier drive
        levels[i] = rms_db * 0.35 + (18.0 - crest) * 0.85

    # Local before/after jump magnitude across +-4s windows
    rad = max(2, int(round(4.0 / max(times[1] - times[0], 0.1)))) if len(times) > 1 else 2
    jumps = np.zeros(len(times), dtype=np.float64)
    for i in range(rad, len(times) - rad):
        before = float(np.median(levels[i - rad : i]))
        after = float(np.median(levels[i : i + rad]))
        jumps[i] = abs(after - before)
    if float(np.max(jumps)) > 1e-6:
        jumps /= float(np.max(jumps))
    return jumps.astype(np.float32)


def _compute_foote_novelty(X_norm: np.ndarray, kernel_radius: int = 4) -> np.ndarray:
    """Compute diagonal checkerboard novelty curve from timbre feature sequence."""
    n = X_norm.shape[0]
    if n < 2 * kernel_radius + 1:
        return np.zeros(n, dtype=np.float32)

    norms = np.linalg.norm(X_norm, axis=1, keepdims=True) + 1e-8
    U = X_norm / norms
    ssm = U @ U.T

    size = 2 * kernel_radius
    kernel = np.ones((size, size), dtype=np.float64)
    kernel[:kernel_radius, kernel_radius:] = -1.0
    kernel[kernel_radius:, :kernel_radius] = -1.0
    # Gaussian taper
    ax = np.linspace(-1.5, 1.5, size)
    gx, gy = np.meshgrid(ax, ax)
    gauss = np.exp(-(gx**2 + gy**2) / 1.2)
    kernel *= gauss

    novelty = np.zeros(n, dtype=np.float64)
    for i in range(kernel_radius, n - kernel_radius):
        patch = ssm[i - kernel_radius : i + kernel_radius, i - kernel_radius : i + kernel_radius]
        novelty[i] = max(0.0, float(np.sum(patch * kernel)))

    if float(np.max(novelty)) > 1e-8:
        novelty /= float(np.max(novelty))
    return novelty.astype(np.float32)


def segment_guitar_track(
    y_mono: np.ndarray,
    sr: int,
    beat_times: np.ndarray | None = None,
    min_segment_sec: float = 5.0,
    max_segments: int = 8,
    step_sec: float = 0.5,
) -> SegmentationResult:
    """
    Detect tone-consistent time segments along the isolated guitar track.
    Combines ruptures PELT change-point detection with Foote novelty verification.
    """
    duration = len(y_mono) / sr
    if duration <= min_segment_sec * 1.5:
        return SegmentationResult(
            segments=[(0.0, round(duration, 2))],
            novelty_times=np.array([0.0, duration], dtype=np.float32),
            novelty_curve=np.array([0.0, 0.0], dtype=np.float32),
        )

    times, X_norm, active_flags = _extract_sliding_timbre_matrix(y_mono, sr, step_sec=step_sec)
    novelty = _compute_foote_novelty(X_norm, kernel_radius=max(3, int(round(2.5 / step_sec))))
    gain_jumps = _compute_gain_jump_curve(y_mono, sr, times)
    # Composite cut-importance curve: timbre novelty + clean/overdrive jump!
    combined_novelty = np.clip(0.55 * novelty + 0.45 * gain_jumps, 0.0, 1.0).astype(np.float32)
    if float(np.max(combined_novelty)) > 1e-6:
        combined_novelty /= float(np.max(combined_novelty))

    min_size = max(4, int(round(min_segment_sec / step_sec)))

    # 1. Ruptures PELT on normalized timbre features (slightly sensitive so we don't miss intro transitions)
    n_samples, n_dims = X_norm.shape
    penalty = n_dims * np.log(max(n_samples, 2)) * 1.6
    algo = rpt.Pelt(model="rbf", min_size=min_size, jump=1).fit(X_norm)
    bkps_idx = algo.predict(pen=penalty)  # includes trailing n_samples

    raw_cuts = [float(times[i]) for i in bkps_idx[:-1] if 0 < i < len(times)]

    # 2. Also include strong Clean <-> Overdrive combined_novelty peaks (e.g. intro -> chorus)
    if len(combined_novelty) > 2 * min_size:
        peaks, _ = find_peaks(combined_novelty, height=0.52, prominence=0.22, distance=min_size)
        for p in peaks:
            t_p = float(times[p])
            if all(abs(t_p - tc) >= min_segment_sec * 0.8 for tc in raw_cuts):
                raw_cuts.append(t_p)
        raw_cuts.sort()

    # Limit to top (max_segments - 1) strongest combined (novelty + gain-jump) boundaries
    if len(raw_cuts) > max_segments - 1:
        scored = []
        for t_cut in raw_cuts:
            idx = int(np.argmin(np.abs(times - t_cut)))
            lo = max(0, idx - 2)
            hi = min(len(combined_novelty), idx + 3)
            scored.append((float(np.max(combined_novelty[lo:hi])), t_cut))
        scored.sort(key=lambda x: x[0], reverse=True)
        raw_cuts = sorted([t for _, t in scored[: max_segments - 1]])

    # 3. Snap cut boundaries lightly to nearest musical beat (within 0.6s)
    snapped_cuts: List[float] = []
    for t_cut in raw_cuts:
        if beat_times is not None and len(beat_times) > 0:
            nearest = float(beat_times[int(np.argmin(np.abs(beat_times - t_cut)))])
            if abs(nearest - t_cut) <= 0.6:
                t_cut = nearest
        if t_cut >= min_segment_sec and (duration - t_cut) >= min_segment_sec:
            if not snapped_cuts or (t_cut - snapped_cuts[-1]) >= min_segment_sec:
                snapped_cuts.append(round(t_cut, 2))

    # Build final (start, end) intervals and filter completely silent segments
    boundaries = [0.0] + snapped_cuts + [round(duration, 2)]
    segments: List[Tuple[float, float]] = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        if e - s < 1.0:
            continue
        mask = (times >= s) & (times <= e)
        if np.any(mask) and float(np.mean(active_flags[mask])) < 0.05 and len(boundaries) > 2:
            # Skip pure-silence intro/outro gaps
            continue
        segments.append((s, e))

    if not segments:
        segments = [(0.0, round(duration, 2))]

    return SegmentationResult(
        segments=segments,
        novelty_times=times.astype(np.float32),
        novelty_curve=combined_novelty,
    )
