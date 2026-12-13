from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app.video.tab_to_gp5 import _select_midi_instrument, build_gp5_from_measures

# Standard 6-string guitar tuning (string 1 = high E4 .. string 6 = low E2)
STRING_OPEN_MIDI: Dict[int, int] = {
    1: 64,  # E4
    2: 59,  # B3
    3: 55,  # G3
    4: 50,  # D3
    5: 45,  # A2
    6: 40,  # E2
}
STRING_LABELS: Tuple[str, ...] = ("e", "B", "G", "D", "A", "E")

MIN_GUITAR_MIDI = 40  # E2 (string 6 open)
MAX_GUITAR_MIDI = 84  # C6 (string 1 fret 20)
MAX_FRET = 22
MAX_CHORD_SPAN = 4
MAX_SIMULTANEOUS_NOTES = 3

WORK_SR = 22050
HOP_LENGTH = 512


@dataclass
class DetectedAudioEvent:
    onset_sec: float
    end_sec: float
    midi_notes: List[int]  # 1..3 sorted unique MIDI pitches in [40, 84]
    strength: float


# Candidate fingering: tuple of (string_num 1..6, fret 0..22, midi)
Fingering = Tuple[Tuple[int, int, int], ...]


def _load_mono_audio(wav_path: Path, target_sr: int = WORK_SR) -> Tuple[np.ndarray, int]:
    """Load mono/stereo WAV fast via soundfile and resample to target_sr."""
    data, orig_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    y = np.mean(data, axis=1).astype(np.float32)
    if orig_sr == target_sr:
        return y, target_sr
    if orig_sr == target_sr * 2:
        y = resample_poly(y, 1, 2).astype(np.float32)
        return y, target_sr
    y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    return y, target_sr


def _estimate_grid_origin(
    onset_env: np.ndarray,
    sr: int,
    hop_length: int,
    bpm: float,
) -> float:
    """Find the phase offset in [0, beat_sec) that best aligns the 4/4 beat grid to audio onsets."""
    beat_sec = 60.0 / max(40.0, min(240.0, bpm))
    frame_sec = hop_length / float(sr)
    n_frames = len(onset_env)
    if n_frames < 8:
        return 0.0

    # Test 32 candidate phase shifts across one beat
    best_phase = 0.0
    best_score = -1.0
    times = np.arange(n_frames, dtype=np.float32) * frame_sec
    total_dur = float(times[-1])
    for step in range(32):
        phase = (step / 32.0) * beat_sec
        grid_t = np.arange(phase, total_dur, beat_sec * 0.5)
        idx = np.clip(np.round(grid_t / frame_sec).astype(np.int32), 0, n_frames - 1)
        score = float(np.mean(onset_env[idx])) if len(idx) > 0 else 0.0
        if score > best_score:
            best_score = score
            best_phase = phase
    return float(best_phase)


def _extract_polyphonic_events(
    y: np.ndarray,
    sr: int,
    hop_length: int = HOP_LENGTH,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> List[DetectedAudioEvent]:
    """Detect guitar note onsets and extract 1..3 simultaneous MIDI pitches via pYIN + harmonic CQT."""
    duration = len(y) / float(sr)
    if duration < 0.25 or float(np.max(np.abs(y))) < 1e-4:
        return []

    if progress_cb:
        progress_cb(15, 100, "检测吉他起音事件与动态包络...")

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    rms_peak = float(np.max(rms)) + 1e-8
    rms_db = librosa.amplitude_to_db(rms, ref=rms_peak)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,
        delta=0.075,
        wait=3,
    )
    if len(onset_frames) == 0:
        return []

    if progress_cb:
        progress_cb(35, 100, "提取单音主旋律 (pYIN) 与多音和弦谐波谱 (CQT)...")

    # Fast, accurate melodic pitch contour via pYIN (resolution=0.25 semitones, hop=2*hop_length for 2x speed)
    pyin_hop = hop_length * 2
    f0_hz, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=float(librosa.midi_to_hz(MIN_GUITAR_MIDI)),
        fmax=float(librosa.midi_to_hz(MAX_GUITAR_MIDI)),
        sr=sr,
        frame_length=2048,
        hop_length=pyin_hop,
        resolution=0.25,
        fill_na=np.nan,
    )

    # Semitone-resolution CQT across standard guitar MIDI range [40..84] (24 bins/oct -> fold to 45 exact semitones)
    n_semitones = MAX_GUITAR_MIDI - MIN_GUITAR_MIDI + 1  # 45
    cqt_mag = np.abs(
        librosa.cqt(
            y=y,
            sr=sr,
            hop_length=hop_length,
            fmin=float(librosa.midi_to_hz(MIN_GUITAR_MIDI - 0.25)),
            n_bins=n_semitones * 2,
            bins_per_octave=24,
        )
    )
    # Fold 2 half-semitone bins per MIDI pitch via max pooling
    cqt_semi = np.maximum(cqt_mag[0::2, :], cqt_mag[1::2, :])  # shape: (45, T)
    cqt_global_peak = float(np.max(cqt_semi)) + 1e-8
    cqt_db = librosa.amplitude_to_db(cqt_semi, ref=cqt_global_peak)

    if progress_cb:
        progress_cb(60, 100, f"解析 {len(onset_frames)} 个起音窗口的和弦与旋律音高...")

    n_frames = cqt_db.shape[1]
    n_pyin = len(f0_hz)
    frame_sec = hop_length / float(sr)
    events: List[DetectedAudioEvent] = []
    onset_max_env = float(np.max(onset_env)) + 1e-8

    for idx_o, f_start in enumerate(onset_frames):
        f_start_i = int(f_start)
        f_next_i = int(onset_frames[idx_o + 1]) if idx_o + 1 < len(onset_frames) else n_frames
        if f_start_i >= n_frames:
            continue

        # Analysis window right after pick transient: +1..+7 frames (~23ms .. 160ms)
        w0 = min(n_frames - 1, f_start_i + 1)
        w1 = min(n_frames, max(w0 + 2, min(f_next_i, f_start_i + 7)))

        win_rms_db = float(np.max(rms_db[f_start_i:w1])) if w1 > f_start_i else -80.0
        if win_rms_db < -34.0:
            continue

        # 1. Primary melodic pitch from pYIN
        p0 = min(n_pyin - 1, max(0, w0 // 2))
        p1 = min(n_pyin, max(p0 + 1, (w1 + 1) // 2))
        pyin_midi: Optional[int] = None
        if p1 > p0:
            sub_f0 = f0_hz[p0:p1]
            sub_vp = voiced_probs[p0:p1]
            valid = np.isfinite(sub_f0) & (sub_vp >= 0.30)
            if np.any(valid):
                midis_v = librosa.hz_to_midi(sub_f0[valid])
                cand_m = int(round(float(np.median(midis_v))))
                if MIN_GUITAR_MIDI <= cand_m <= MAX_GUITAR_MIDI:
                    pyin_midi = cand_m

        # 2. Polyphonic peak picking from harmonic CQT
        spec = np.mean(cqt_db[:, w0:w1], axis=1)  # shape (45,)
        local_peak = float(np.max(spec))
        if local_peak < -38.0:
            continue

        # Identify local spectral maxima within 10 dB of this onset's peak
        peaks: List[Tuple[float, int]] = []
        for b in range(n_semitones):
            val = float(spec[b])
            if val < local_peak - 10.5 or val < -40.0:
                continue
            left_ok = (b == 0) or (val >= float(spec[b - 1]))
            right_ok = (b == n_semitones - 1) or (val >= float(spec[b + 1]))
            if left_ok and right_ok:
                peaks.append((val, MIN_GUITAR_MIDI + b))

        peaks.sort(key=lambda item: item[0], reverse=True)

        chosen: List[Tuple[int, float]] = []
        if pyin_midi is not None:
            p_bin = pyin_midi - MIN_GUITAR_MIDI
            p_energy = float(spec[p_bin])
            # Only trust pYIN if it has reasonable CQT support (not an octave error into silence)
            if p_energy >= local_peak - 12.0:
                chosen.append((pyin_midi, p_energy + 1.5))

        for energy, midi_val in peaks:
            if len(chosen) >= MAX_SIMULTANEOUS_NOTES:
                break
            # Avoid near-duplicate adjacent semitone bleed
            if any(abs(midi_val - m) <= 1 for m, _ in chosen):
                continue

            # Harmonic overtone suppression relative to already chosen lower fundamentals
            is_overtone = False
            for base_m, base_e in chosen:
                diff = midi_val - base_m
                if diff == 12 and energy < base_e - 3.2:
                    is_overtone = True
                    break
                if diff == 19 and energy < base_e - 3.8:
                    is_overtone = True
                    break
                if diff in (24, 28, 31) and energy < base_e - 2.5:
                    is_overtone = True
                    break
            if is_overtone:
                continue

            # Secondary chord notes must be reasonably strong relative to local peak
            if chosen and energy < local_peak - 7.5:
                continue
            chosen.append((midi_val, energy))

        if not chosen and peaks:
            chosen.append((peaks[0][1], peaks[0][0]))

        if not chosen:
            continue

        midi_list = sorted({int(np.clip(m, MIN_GUITAR_MIDI, MAX_GUITAR_MIDI)) for m, _ in chosen})
        midi_list = midi_list[:MAX_SIMULTANEOUS_NOTES]

        onset_sec = float(f_start_i * frame_sec)
        end_sec = float(min(f_next_i, f_start_i + 32) * frame_sec)
        strength = float(onset_env[min(f_start_i, len(onset_env) - 1)] / onset_max_env)

        events.append(
            DetectedAudioEvent(
                onset_sec=onset_sec,
                end_sec=max(onset_sec + 0.05, end_sec),
                midi_notes=midi_list,
                strength=strength,
            )
        )

    return events


def _fingering_emission_cost(fingering: Fingering) -> float:
    """Static biomechanical comfort cost for a 1..3-note guitar fingering."""
    frets = [f for _, f, _ in fingering]
    strings = [s for s, _, _ in fingering]
    fretted = [f for f in frets if f > 0]

    cost = 0.0
    for f in frets:
        if f == 0:
            cost -= 0.35  # Open string ergonomic bonus
        elif f <= 12:
            cost += 0.06 * f
        elif f <= 15:
            cost += 0.72 + 0.14 * (f - 12)
        else:
            cost += 1.14 + 0.35 * (f - 15)  # Strong preference for frets 0-15

    if len(fretted) >= 2:
        span = max(fretted) - min(fretted)
        cost += 0.45 * span

    # Discourage awkward open-string + high-fret (>= 7) simultaneous chords
    if len(frets) >= 2 and 0 in frets and fretted and max(fretted) >= 7:
        cost += 3.5 + 0.35 * (max(fretted) - 6)

    if len(strings) >= 2:
        s_sorted = sorted(strings)
        gaps = sum(max(0, (s_sorted[i + 1] - s_sorted[i]) - 1) for i in range(len(s_sorted) - 1))
        cost += 1.15 * gaps  # Strongly prefer adjacent strings for dyads / power chords

    return cost


def _generate_candidate_fingerings(midi_notes: Sequence[int]) -> List[Fingering]:
    """Generate valid playable 6-string fingerings for 1..3 simultaneous MIDI pitches."""
    notes = sorted({int(np.clip(m, MIN_GUITAR_MIDI, MAX_GUITAR_MIDI)) for m in midi_notes})[:MAX_SIMULTANEOUS_NOTES]

    def _search(target_notes: List[int]) -> List[Fingering]:
        per_note_opts: List[List[Tuple[int, int, int]]] = []
        for m in target_notes:
            opts: List[Tuple[int, int, int]] = []
            for st in range(1, 7):
                fr = m - STRING_OPEN_MIDI[st]
                if 0 <= fr <= MAX_FRET:
                    opts.append((st, fr, m))
            if not opts:
                return []
            per_note_opts.append(opts)

        results: List[Fingering] = []

        def _bt(idx: int, used_strings: int, cur: List[Tuple[int, int, int]]) -> None:
            if idx == len(per_note_opts):
                fretted = [f for _, f, _ in cur if f > 0]
                if len(fretted) >= 2 and (max(fretted) - min(fretted)) > MAX_CHORD_SPAN:
                    return
                results.append(tuple(sorted(cur, key=lambda x: x[0])))
                return
            for st, fr, m in per_note_opts[idx]:
                bit = 1 << st
                if used_strings & bit:
                    continue
                # Early prune stretch > MAX_CHORD_SPAN
                if fr > 0:
                    cur_fretted = [f for _, f, _ in cur if f > 0]
                    if cur_fretted:
                        if max(max(cur_fretted), fr) - min(min(cur_fretted), fr) > MAX_CHORD_SPAN:
                            continue
                cur.append((st, fr, m))
                _bt(idx + 1, used_strings | bit, cur)
                cur.pop()

        _bt(0, 0, [])
        results.sort(key=_fingering_emission_cost)
        return results[:16]

    cands = _search(notes)
    if cands:
        return cands

    # Fallback: if a 3-note chord has no stretch <= 4 fingering, drop middle or highest note
    if len(notes) == 3:
        for pair in ([notes[0], notes[1]], [notes[0], notes[2]], [notes[1], notes[2]]):
            cands = _search(pair)
            if cands:
                return cands
    if len(notes) >= 2:
        for single in ([notes[0]], [notes[-1]]):
            cands = _search(single)
            if cands:
                return cands
    return []


def _hand_position(fingering: Fingering) -> Optional[float]:
    fretted = [f for _, f, _ in fingering if f > 0]
    if not fretted:
        return None
    return float(np.mean(fretted))


def _transition_cost(prev_f: Fingering, curr_f: Fingering, dt_sec: float) -> float:
    """Biomechanical left-hand shift cost between consecutive fingerings."""
    pos_prev = _hand_position(prev_f)
    pos_curr = _hand_position(curr_f)

    # Moving to/from open strings requires minimal hand displacement
    if pos_prev is None or pos_curr is None:
        fret_jump = 0.0
        if pos_prev is not None:
            fret_jump = 0.15 * pos_prev
        elif pos_curr is not None:
            fret_jump = 0.15 * pos_curr
    else:
        raw_jump = abs(pos_curr - pos_prev)
        fret_jump = 0.85 * raw_jump
        if raw_jump > 5.0:
            fret_jump += 0.65 * (raw_jump - 5.0)

    # Longer musical rests give the guitarist more time to shift positions cleanly
    time_relax = 1.0 if dt_sec <= 0.6 else max(0.35, 1.0 - 0.35 * min(dt_sec - 0.6, 1.8))

    mean_st_prev = float(np.mean([s for s, _, _ in prev_f]))
    mean_st_curr = float(np.mean([s for s, _, _ in curr_f]))
    string_jump = 0.18 * abs(mean_st_curr - mean_st_prev)

    return fret_jump * time_relax + string_jump


def optimize_guitar_fingerings_viterbi(events: Sequence[DetectedAudioEvent]) -> List[Fingering]:
    """Dynamic Programming (Viterbi) 6-string guitar fingering optimizer.

    Maps each detected MIDI note/chord event to a valid (string 1..6, fret 0..22)
    assignment minimizing cumulative hand position jumps and biomechanical stretch.
    """
    if not events:
        return []

    candidates_per_t: List[List[Fingering]] = []
    valid_indices: List[int] = []
    for idx, ev in enumerate(events):
        cands = _generate_candidate_fingerings(ev.midi_notes)
        if cands:
            candidates_per_t.append(cands)
            valid_indices.append(idx)

    if not candidates_per_t:
        return []

    n_steps = len(candidates_per_t)
    dp: List[List[float]] = []
    backptr: List[List[int]] = []

    # Step 0
    dp.append([_fingering_emission_cost(c) for c in candidates_per_t[0]])
    backptr.append([-1] * len(candidates_per_t[0]))

    # Forward DP
    for t in range(1, n_steps):
        dt = max(0.02, events[valid_indices[t]].onset_sec - events[valid_indices[t - 1]].onset_sec)
        prev_cands = candidates_per_t[t - 1]
        curr_cands = candidates_per_t[t]
        prev_dp = dp[t - 1]

        cur_dp: List[float] = []
        cur_bp: List[int] = []
        for c in curr_cands:
            e_cost = _fingering_emission_cost(c)
            best_val = 1e18
            best_p = 0
            for p_idx, p_cand in enumerate(prev_cands):
                val = prev_dp[p_idx] + _transition_cost(p_cand, c, dt)
                if val < best_val:
                    best_val = val
                    best_p = p_idx
            cur_dp.append(best_val + e_cost)
            cur_bp.append(best_p)
        dp.append(cur_dp)
        backptr.append(cur_bp)

    # Backtrace optimal path
    best_last = int(np.argmin(dp[-1]))
    chosen_rev: List[Fingering] = []
    cur_idx = best_last
    for t in range(n_steps - 1, -1, -1):
        chosen_rev.append(candidates_per_t[t][cur_idx])
        cur_idx = backptr[t][cur_idx]
    chosen_rev.reverse()

    # Align back to original events list length (if any event had empty candidates, unlikely)
    if len(valid_indices) == len(events):
        return chosen_rev

    out: List[Fingering] = []
    ptr = 0
    for idx in range(len(events)):
        if ptr < len(valid_indices) and valid_indices[ptr] == idx:
            out.append(chosen_rev[ptr])
            ptr += 1
        else:
            out.append(())
    return out


def _emit_quantized_beats(
    slot_map: Dict[int, Fingering],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert occupied 16th-note slots (0..15) in one 4/4 bar into:
      1. Structured measure beats (note durations strictly in {4, 8, 16}), AND
      2. Legal GP5 beat specs summing to exactly 16 sixteenths (= 4.0 quarters).
    """
    if not slot_map:
        gp5_rest = [{"d": 1, "r": True, "n": []}]
        struct_rest = [{"slot": 0, "duration": 1, "is_rest": True, "notes": []}]
        return struct_rest, gp5_rest

    def _emit_span(
        start_slot: int,
        n_slots: int,
        fingering: Optional[Fingering],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        s_out: List[Dict[str, Any]] = []
        g_out: List[Dict[str, Any]] = []
        rem = n_slots
        pos = start_slot
        first = True
        # Note beats capped at quarter note (4) so every note has duration in {4, 8, 16};
        # trailing silence or pure rest spans decompose cleanly into legal GP5 durations.
        for sz, denom in ((4, 4), (2, 8), (1, 16)):
            while rem >= sz:
                if first and fingering:
                    notes_payload = [
                        {"string": int(st), "fret": int(fr), "midi": int(m), "duration": denom}
                        for st, fr, m in fingering
                    ]
                    s_out.append({"slot": pos, "duration": denom, "is_rest": False, "notes": notes_payload})
                    g_out.append({"d": denom, "r": False, "n": [(int(st), int(fr)) for st, fr, _ in fingering]})
                    first = False
                else:
                    s_out.append({"slot": pos, "duration": denom, "is_rest": True, "notes": []})
                    g_out.append({"d": denom, "r": True, "n": []})
                pos += sz
                rem -= sz
        return s_out, g_out

    struct_beats: List[Dict[str, Any]] = []
    gp5_beats: List[Dict[str, Any]] = []
    sorted_slots = sorted(slot_map.keys())
    cur = 0
    for idx_s, s_pos in enumerate(sorted_slots):
        if s_pos > cur:
            sb, gb = _emit_span(cur, s_pos - cur, None)
            struct_beats.extend(sb)
            gp5_beats.extend(gb)
        next_pos = sorted_slots[idx_s + 1] if idx_s + 1 < len(sorted_slots) else 16
        span = max(1, next_pos - s_pos)
        sb, gb = _emit_span(s_pos, span, slot_map[s_pos])
        struct_beats.extend(sb)
        gp5_beats.extend(gb)
        cur = next_pos

    return struct_beats, gp5_beats


def _render_system_ascii_tab(system_bars: List[Dict[str, Any]]) -> Tuple[List[str], str]:
    """Render 1..4 bars into a crisp 6-string monospace ASCII TAB block."""
    # Determine slot width per bar (2 chars if all frets < 10, else 3 chars so '12-' stays aligned)
    lines = [f"{lbl}|" for lbl in STRING_LABELS]
    for bar in system_bars:
        slot_notes: Dict[int, Dict[int, int]] = {}
        max_fret_in_bar = 0
        for beat in bar.get("beats", []):
            if beat.get("is_rest"):
                continue
            sl = int(beat.get("slot", 0))
            for n in beat.get("notes", []):
                st = int(n["string"])
                fr = int(n["fret"])
                slot_notes.setdefault(sl, {})[st] = fr
                if fr > max_fret_in_bar:
                    max_fret_in_bar = fr

        cell_w = 3 if max_fret_in_bar >= 10 else 2
        for st_idx in range(6):
            st_num = st_idx + 1
            seg_chars: List[str] = []
            for sl in range(16):
                if sl in slot_notes and st_num in slot_notes[sl]:
                    txt = str(slot_notes[sl][st_num])
                    seg_chars.append(txt.ljust(cell_w, "-"))
                else:
                    seg_chars.append("-" * cell_w)
            lines[st_idx] += "".join(seg_chars) + "|"

    return lines, "\n".join(lines)


def _find_segment_for_time(segments: Sequence[Dict[str, Any]], t_sec: float) -> Optional[Dict[str, Any]]:
    for s in segments:
        if float(s.get("start_sec", 0.0)) <= t_sec <= float(s.get("end_sec", 0.0)):
            return s
    return segments[0] if segments else None


def transcribe_wav_to_tab_data(
    wav_path: Path,
    bpm: float,
    segments: Optional[Sequence[Dict[str, Any]]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Core Audio-to-TAB pipeline: WAV -> Onsets -> pYIN+CQT -> Viterbi Fingering -> Measures + Systems."""
    t0 = time.perf_counter()
    segs = list(segments or [])
    bpm_clean = float(np.clip(bpm if bpm and bpm > 0 else 120.0, 50.0, 220.0))

    if progress_cb:
        progress_cb(5, 100, f"加载吉他分轨音频 {wav_path.name}...")
    y, sr = _load_mono_audio(wav_path, target_sr=WORK_SR)
    duration_sec = round(len(y) / float(sr), 2)

    events = _extract_polyphonic_events(y, sr, hop_length=HOP_LENGTH, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(75, 100, f"Viterbi 动态规划优化 {len(events)} 个音符/和弦的六弦指法把位...")
    fingerings = optimize_guitar_fingerings_viterbi(events)

    # Align events onto 16th-note 4/4 grid
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    grid_origin = _estimate_grid_origin(onset_env, sr=sr, hop_length=HOP_LENGTH, bpm=bpm_clean)
    beat_sec = 60.0 / bpm_clean
    sixteenth_sec = beat_sec / 4.0
    bar_sec = beat_sec * 4.0

    total_bars = max(1, int(np.ceil(max(duration_sec - grid_origin, bar_sec) / bar_sec)))
    bar_slots: List[Dict[int, Fingering]] = [{} for _ in range(total_bars)]
    bar_slot_strength: List[Dict[int, float]] = [{} for _ in range(total_bars)]

    for ev, fing in zip(events, fingerings):
        if not fing:
            continue
        rel_t = max(0.0, ev.onset_sec - grid_origin)
        global_slot = int(round(rel_t / sixteenth_sec))
        b_idx = global_slot // 16
        s_in_bar = global_slot % 16
        if 0 <= b_idx < total_bars:
            prev_str = bar_slot_strength[b_idx].get(s_in_bar, -1.0)
            if ev.strength > prev_str:
                bar_slots[b_idx][s_in_bar] = fing
                bar_slot_strength[b_idx][s_in_bar] = ev.strength

    # Trim trailing completely empty bars beyond the last sounding bar (keep at least 1 bar)
    last_active_bar = max((bi for bi, sm in enumerate(bar_slots) if sm), default=0)
    bar_slots = bar_slots[: last_active_bar + 1]

    measures_json: List[Dict[str, Any]] = []
    gp5_measures_with_markers: List[Tuple[List[Dict[str, Any]], Optional[str]]] = []
    last_seg_id: Optional[str] = None

    total_notes = 0
    chord_events_count = 0
    string_counts: Dict[int, int] = {s: 0 for s in range(1, 7)}
    fret_values: List[int] = []

    for b_idx, slot_map in enumerate(bar_slots):
        b_start = round(grid_origin + b_idx * bar_sec, 2)
        b_end = round(min(duration_sec, grid_origin + (b_idx + 1) * bar_sec), 2)
        mid_t = 0.5 * (b_start + b_end)
        seg = _find_segment_for_time(segs, mid_t)
        seg_id = str(seg.get("segment_id")) if seg and seg.get("segment_id") else None
        marker = None
        if seg and seg_id != last_seg_id:
            anchor_name = str(seg.get("matched_anchor_name") or seg.get("label_zh") or "")
            marker = f"{seg_id} {anchor_name[:20]}".strip()
            last_seg_id = seg_id

        struct_beats, gp5_beats = _emit_quantized_beats(slot_map)
        for b in struct_beats:
            if not b["is_rest"] and b["notes"]:
                if len(b["notes"]) >= 2:
                    chord_events_count += 1
                for n in b["notes"]:
                    total_notes += 1
                    string_counts[int(n["string"])] += 1
                    fret_values.append(int(n["fret"]))

        measures_json.append(
            {
                "bar_index": b_idx + 1,
                "start_sec": b_start,
                "end_sec": b_end,
                "segment_id": seg_id,
                "marker": marker,
                "beats": struct_beats,
            }
        )
        gp5_measures_with_markers.append((gp5_beats, marker))

    # Group bars 4 bars per system for clean interactive frontend TAB rendering
    systems: List[Dict[str, Any]] = []
    bars_per_system = 4
    for s_start in range(0, len(measures_json), bars_per_system):
        chunk = measures_json[s_start : s_start + bars_per_system]
        ascii_lines, ascii_tab = _render_system_ascii_tab(chunk)
        sys_marker = next((b["marker"] for b in chunk if b.get("marker")), None)
        systems.append(
            {
                "system_index": len(systems) + 1,
                "bar_start": chunk[0]["bar_index"],
                "bar_end": chunk[-1]["bar_index"],
                "start_sec": chunk[0]["start_sec"],
                "end_sec": chunk[-1]["end_sec"],
                "segment_id": chunk[0].get("segment_id"),
                "marker": sys_marker,
                "bars": chunk,
                "ascii_lines": ascii_lines,
                "ascii_tab": ascii_tab,
            }
        )

    fret_stats = {
        "min_fret": int(min(fret_values)) if fret_values else 0,
        "max_fret": int(max(fret_values)) if fret_values else 0,
        "median_fret": round(float(np.median(fret_values)), 1) if fret_values else 0.0,
        "mean_fret": round(float(np.mean(fret_values)), 1) if fret_values else 0.0,
        "pct_within_0_15": round(
            100.0 * sum(1 for f in fret_values if f <= 15) / max(1, len(fret_values)), 1
        )
        if fret_values
        else 0.0,
        "string_distribution": {f"S{s}": c for s, c in string_counts.items()},
    }

    return {
        "bpm": bpm_clean,
        "duration_sec": duration_sec,
        "grid_origin_sec": round(grid_origin, 3),
        "measures_count": len(measures_json),
        "systems_count": len(systems),
        "events_detected": len(events),
        "notes_transcribed": total_notes,
        "chord_events": chord_events_count,
        "fret_stats": fret_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "measures": measures_json,
        "systems": systems,
        "_gp5_measures_with_markers": gp5_measures_with_markers,
    }


def transcribe_guitar_audio_to_tab(
    out_dir: Path,
    force: bool = False,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Pure-audio Guitar Stem -> Structured TAB + Preview + Verified GP5 transcriber.

    Reads `<out_dir>/analysis_result.json` -> `guitar_stem_path`, transcribes the isolated
    guitar WAV 100% offline using onset detection + pYIN + harmonic CQT + Viterbi 6-string
    fingering optimization, and writes:
      - `<out_dir>/audio_tab.gp5` (round-trip verified via PyGuitarPro)
      - `<out_dir>/audio_tab.json` (complete structured measures, systems, and stats)
      - `<out_dir>/audio_tab_preview.json` (4-bars-per-system structured + ASCII preview)
    """
    out_dir = Path(out_dir)
    analysis_path = out_dir / "analysis_result.json"
    if not analysis_path.exists():
        raise FileNotFoundError(f"缺少音频分析结果文件: {analysis_path}")

    gp5_path = out_dir / "audio_tab.gp5"
    tab_json_path = out_dir / "audio_tab.json"
    preview_json_path = out_dir / "audio_tab_preview.json"

    if gp5_path.exists() and tab_json_path.exists() and preview_json_path.exists() and not force:
        cached = json.loads(tab_json_path.read_text(encoding="utf-8"))
        if progress_cb:
            progress_cb(
                100,
                100,
                f"已命中音频扒谱缓存（{cached.get('measures_count', 0)} 小节，{cached.get('notes_transcribed', 0)} 音符）",
            )
        return cached

    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    guitar_stem_str = analysis.get("guitar_stem_path")
    if not guitar_stem_str:
        raise FileNotFoundError("analysis_result.json 中未包含 guitar_stem_path")
    guitar_wav = Path(guitar_stem_str)
    if not guitar_wav.exists():
        raise FileNotFoundError(f"吉他分轨文件不存在: {guitar_wav}")

    t_all = time.perf_counter()
    bpm = float(analysis.get("bpm", 120.0))
    segments = analysis.get("segments", [])
    title = Path(str(analysis.get("source_file", out_dir.name))).stem
    artist = str(analysis.get("genre_style_name", "ToneCraft Audio-to-TAB"))
    key_hint = str(analysis.get("key_hint", ""))
    midi_inst = _select_midi_instrument(analysis)

    result = transcribe_wav_to_tab_data(
        wav_path=guitar_wav,
        bpm=bpm,
        segments=segments,
        progress_cb=progress_cb,
    )
    gp5_measures_with_markers = result.pop("_gp5_measures_with_markers")

    if progress_cb:
        progress_cb(90, 100, "生成并往返校验 Guitar Pro 5 (.gp5) 文件...")

    build_gp5_from_measures(
        output_gp5=gp5_path,
        title=title,
        artist=artist,
        bpm=result["bpm"],
        midi_instrument=midi_inst,
        measures_with_markers=gp5_measures_with_markers,
    )

    total_elapsed = round(time.perf_counter() - t_all, 2)
    summary_header = {
        "source": "audio_to_tab",
        "title": title,
        "artist": artist,
        "key_hint": key_hint,
        "bpm": result["bpm"],
        "duration_sec": result["duration_sec"],
        "guitar_stem_path": str(guitar_wav),
        "gp5_path": str(gp5_path),
        "gp5_size_bytes": gp5_path.stat().st_size,
        "audio_tab_json_path": str(tab_json_path),
        "preview_json_path": str(preview_json_path),
        "measures_count": result["measures_count"],
        "systems_count": result["systems_count"],
        "events_detected": result["events_detected"],
        "notes_transcribed": result["notes_transcribed"],
        "chord_events": result["chord_events"],
        "fret_stats": result["fret_stats"],
        "elapsed_sec": total_elapsed,
    }

    full_payload = {
        **summary_header,
        "grid_origin_sec": result["grid_origin_sec"],
        "measures": result["measures"],
        "systems": result["systems"],
    }
    preview_payload = {
        **summary_header,
        "bars_per_system": 4,
        "systems": result["systems"],
    }

    tab_json_path.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    preview_json_path.write_text(json.dumps(preview_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if progress_cb:
        progress_cb(
            100,
            100,
            f"音频扒谱完成：{result['measures_count']} 小节 / {result['notes_transcribed']} 音符 ({total_elapsed}s)",
        )

    return full_payload
