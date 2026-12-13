from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from app.adapter.gear_translator import translate_recipe_to_gear
from app.audio.decoder import compute_file_sha256, decode_to_wav
from app.audio.features import (
    compute_frame_observability_curves,
    extract_segment_dsp_features,
)
from app.audio.music_meta import classify_playing_texture, extract_bpm_and_key
from app.audio.segmenter import SegmentationResult, segment_guitar_track
from app.audio.separator import SeparationMode, SeparationOutput, separate_guitar_stem
from app.schemas.tone import DSPFeatures, GearProfile, SegmentAnalysis, SongAnalysisResult
from app.tone_db.synthetic_bank import SyntheticToneBank


@dataclass
class DiagnosticContext:
    guitar_mono: np.ndarray
    sample_rate: int
    seg_result: SegmentationResult
    curves: Dict[str, np.ndarray]
    separation_info: Optional[SeparationOutput]
    anchor_ltas: Dict[str, Dict[str, float]]


def analyze_song(
    input_path: Path,
    gear_profile: GearProfile,
    data_dir: Path,
    skip_separation: bool = False,
    device: Optional[str] = None,
    force_separate: bool = False,
    separation_mode: SeparationMode = "roformer_cascade",
) -> Tuple[SongAnalysisResult, DiagnosticContext]:
    """Run the full Phase 1 audio analysis pipeline on an MP3/MP4/WAV file."""
    input_path = input_path.resolve()
    file_hash = compute_file_sha256(input_path)
    cache_dir = data_dir / "cache" / file_hash
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Decode to canonical 44.1kHz stereo WAV
    decoded_wav = cache_dir / "decoded.wav"
    if not decoded_wav.exists():
        decode_to_wav(input_path, decoded_wav, sample_rate=44100, channels=2)

    # 2. Demucs 6-stem guitar separation (or bypass for direct guitar-only testing)
    sep_info: Optional[SeparationOutput] = None
    if skip_separation:
        guitar_wav = decoded_wav
        backing_wav = decoded_wav
    else:
        sep_info = separate_guitar_stem(
            decoded_wav,
            cache_dir=cache_dir,
            model_name="htdemucs_6s",
            separation_mode=separation_mode,
            device=device,
            force=force_separate,
        )
        guitar_wav = sep_info.guitar_wav
        backing_wav = sep_info.backing_no_guitar_wav

    # Load full mix (for stable BPM/Key) and isolated guitar stem
    mix_np, sr_mix = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
    mix_mono = np.mean(mix_np, axis=1)

    guitar_np, sr = sf.read(str(guitar_wav), dtype="float32", always_2d=True)
    guitar_stereo = guitar_np.T  # (channels, samples)
    guitar_mono = np.mean(guitar_stereo, axis=0)
    duration_sec = round(len(guitar_mono) / sr, 2)

    # 3. Lightweight musical metadata (BPM, beats, key)
    bpm, beat_times, key_hint = extract_bpm_and_key(mix_mono, sr_mix)

    # 4. Automatic tone segmentation (allow up to 10 candidates before merging adjacent same-tone segments)
    seg_result = segment_guitar_track(
        guitar_mono,
        sr=sr,
        beat_times=beat_times,
        min_segment_sec=5.0,
        max_segments=10,
    )

    # 5. Extract DSP features per raw segment
    raw_seg_features: List[Tuple[float, float, np.ndarray, DSPFeatures]] = []
    for start_s, end_s in seg_result.segments:
        s_idx = max(0, int(start_s * sr))
        e_idx = min(guitar_stereo.shape[1], int(end_s * sr))
        seg_stereo = guitar_stereo[:, s_idx:e_idx]
        if seg_stereo.shape[1] < sr // 2:
            continue
        feats = extract_segment_dsp_features(seg_stereo, sr=sr, bpm=bpm)
        raw_seg_features.append((start_s, end_s, np.mean(seg_stereo, axis=0), feats))

    # 6. Within-song relative delta pass (critical for detecting Boost kicks on Chorus/Solo)
    def _apply_within_song_deltas(items: List[Tuple[float, float, np.ndarray, DSPFeatures]]) -> None:
        if len(items) < 2:
            return
        active_feats = [f for _, _, _, f in items if f.active_ratio >= 0.15]
        if not active_feats:
            return
        base_feat = min(active_feats, key=lambda f: f.gain_score)
        for _, _, _, f in items:
            f.within_song_gain_jump = round(f.gain_score - base_feat.gain_score, 2)
            f.within_song_mid_jump_db = round(
                f.mid_hump_ratio_db - base_feat.mid_hump_ratio_db, 2
            )

    _apply_within_song_deltas(raw_seg_features)

    # 7. Match against separation-domain-calibrated Synthetic Tone Bank & merge adjacent same-tone segments
    if skip_separation:
        bank_filename = "synthetic_bank_dry_v2.json"
        cal_mode = "none"
    elif separation_mode in ("roformer_cascade", "bs_roformer_sw"):
        bank_filename = "synthetic_bank_roformer_v2.json"
        cal_mode = "bs_roformer_sw"
    else:
        bank_filename = "synthetic_bank_demucs_v2.json"
        cal_mode = "htdemucs_6s"

    tone_bank = SyntheticToneBank(
        cache_path=data_dir / "tone_bank" / bank_filename,
        demucs_calibrate=not skip_separation,
        device=device,
        calibration_mode=cal_mode,
    )

    prelim_matches = [tone_bank.match_and_refine(f)[0].anchor_id for _, _, _, f in raw_seg_features]
    merged_intervals: List[Tuple[float, float]] = []
    for i, (s_sec, e_sec, _, feats) in enumerate(raw_seg_features):
        if (
            merged_intervals
            and prelim_matches[i] == prelim_matches[i - 1]
            and abs(feats.gain_score - raw_seg_features[i - 1][3].gain_score) < 1.3
            and abs(s_sec - merged_intervals[-1][1]) <= 0.5
        ):
            merged_intervals[-1] = (merged_intervals[-1][0], e_sec)
        else:
            merged_intervals.append((s_sec, e_sec))

    # Recompute unified features on merged intervals if any merges occurred
    if len(merged_intervals) != len(raw_seg_features):
        final_seg_features: List[Tuple[float, float, np.ndarray, DSPFeatures]] = []
        for start_s, end_s in merged_intervals:
            s_idx = max(0, int(start_s * sr))
            e_idx = min(guitar_stereo.shape[1], int(end_s * sr))
            seg_stereo = guitar_stereo[:, s_idx:e_idx]
            feats = extract_segment_dsp_features(seg_stereo, sr=sr, bpm=bpm)
            final_seg_features.append((start_s, end_s, np.mean(seg_stereo, axis=0), feats))
        _apply_within_song_deltas(final_seg_features)
    else:
        final_seg_features = raw_seg_features

    segment_analyses: List[SegmentAnalysis] = []
    anchor_ltas: Dict[str, Dict[str, float]] = {}

    for idx, (start_s, end_s, seg_mono, feats) in enumerate(final_seg_features, start=1):
        seg_id = f"S{idx}"
        anchor, match_score, recipe = tone_bank.match_and_refine(feats)
        texture = classify_playing_texture(seg_mono, sr, feats)
        gear_advice = translate_recipe_to_gear(recipe, gear_profile)

        anchor_ltas[seg_id] = tone_bank.fingerprints[anchor.anchor_id].ltas_bands_db
        segment_analyses.append(
            SegmentAnalysis(
                segment_id=seg_id,
                start_sec=round(start_s, 2),
                end_sec=round(end_s, 2),
                label_zh=f"{anchor.name_zh}",
                playing_texture=texture,
                matched_anchor_id=anchor.anchor_id,
                matched_anchor_name=anchor.name_zh,
                match_score=match_score,
                style_tags=anchor.style_tags,
                dsp_features=feats,
                signal_chain=recipe,
                gear_advice=gear_advice,
            )
        )

    result = SongAnalysisResult(
        source_file=str(input_path),
        file_hash=file_hash,
        duration_sec=duration_sec,
        sample_rate=sr,
        bpm=bpm,
        key_hint=key_hint,
        guitar_stem_path=str(guitar_wav),
        backing_stem_path=str(backing_wav),
        gear_profile=gear_profile,
        segments=segment_analyses,
    )

    curves = compute_frame_observability_curves(guitar_mono, sr=sr, step_sec=0.5, win_sec=1.5)
    diag = DiagnosticContext(
        guitar_mono=guitar_mono,
        sample_rate=sr,
        seg_result=seg_result,
        curves=curves,
        separation_info=sep_info,
        anchor_ltas=anchor_ltas,
    )
    return result, diag
