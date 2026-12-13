from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from app.schemas.tone import DSPFeatures


@dataclass(frozen=True)
class BranchDecision:
    branch_id: str
    candidate_ids: Tuple[str, ...]
    sat_idx: float
    reason: str


def compute_harmonic_saturation_index(f: DSPFeatures) -> float:
    """Estimate pure harmonic saturation (0..10) from mid-high spectral contrast & flatness.

    Unlike composite gain_score, this metric is invariant to strong pick transients (e.g., AC/DC
    cranked Marshall Plexi with high Crest Factor) and Demucs sub-bass bleed.
    """
    c_sat = float(np.clip((20.8 - f.spectral_contrast_midhigh) / 8.8, 0.0, 1.0))
    f_sat = float(np.clip((np.log10(max(f.spectral_flatness_midhigh, 1e-4)) + 2.4) / 1.9, 0.0, 1.0))
    return round(10.0 * (0.55 * c_sat + 0.45 * f_sat), 2)


def route_tone_branch(f: DSPFeatures) -> BranchDecision:
    """Stage-1 Hierarchical Multi-Branch Tone Router.

    Separates electric guitar segments into 5 physically distinct acoustic branches so
    cross-regime artifacts (e.g., double-tracked rock stereo width triggering 80s Chorus Clean,
    or Demucs mid_hump offset pushing Classic Crunch into Clean) cannot corrupt tone retrieval.
    """
    sat_idx = compute_harmonic_saturation_index(f)
    high_reg = f.median_f0_hz >= 255.0
    lt_hi = f.ltas_bands_db.get("high_2000_5000", -6.0)

    # 1. Explicit Tremolo Clean
    if f.tremolo_hz is not None and sat_idx < 5.5 and f.gain_score < 4.8:
        return BranchDecision(
            branch_id="branch_clean",
            candidate_ids=("vintage_tremolo_surf", "fender_glassy_clean"),
            sat_idx=sat_idx,
            reason=f"检测到周期性 Tremolo ({f.tremolo_hz:.1f}Hz) 清音分支",
        )

    # 2. Genuine Spatial / Ambient / Shoegaze Branch
    # Distinguish TRUE wet spatial/modulation tones from dry double-tracked stereo rock/metal!
    has_genuine_delay = f.delay_detected and f.delay_confidence >= 0.30
    has_lush_clean_chorus = (
        sat_idx < 5.4
        and f.gain_score < 4.6
        and f.chorus_score >= 0.24
        and f.rt60_proxy_sec >= 1.4
        and not (f.spectral_contrast_midhigh >= 19.5 and lt_hi < -13.0)
    )
    has_shoegaze_wash = (
        sat_idx >= 6.0
        and f.rt60_proxy_sec >= 3.8
        and f.stereo_width >= 0.36
        and f.chorus_score >= 0.36
    )

    if has_genuine_delay and sat_idx < 5.4 and f.gain_score < 4.8:
        return BranchDecision(
            branch_id="branch_ambient_fx",
            candidate_ids=("ambient_dotted8_clean", "chorus_80s_dream_clean"),
            sat_idx=sat_idx,
            reason=f"检测到节拍延迟 ({f.delay_ms}ms) 氛围空间分支",
        )

    if has_shoegaze_wash:
        # Lush cathedral-reverb wide stereo Shoegaze wash (ambient_fx / fuzz wall)
        if sat_idx >= 8.3 and f.gain_score >= 6.4:
            return BranchDecision(
                branch_id="branch_ambient_fx",
                candidate_ids=("shoegaze_wall_fuzz", "chorus_80s_dream_clean"),
                sat_idx=sat_idx,
                reason="高饱和大空间立体声盯鞋音墙分支",
            )
        return BranchDecision(
            branch_id="branch_ambient_fx",
            candidate_ids=("chorus_80s_dream_clean", "ambient_dotted8_clean", "shoegaze_wall_fuzz"),
            sat_idx=sat_idx,
            reason="宽立体声大混响氛围/盯鞋调制分支",
        )

    if has_lush_clean_chorus:
        return BranchDecision(
            branch_id="branch_ambient_fx",
            candidate_ids=("chorus_80s_dream_clean", "ambient_dotted8_clean"),
            sat_idx=sat_idx,
            reason="清音立体声合唱调制分支",
        )

    # 3. Lead Solo / Singing Melodic Branch
    # Case A: High-register saturated solo (f0 >= 255Hz, clear harmonic or mid-hump solo presence)
    is_high_reg_solo = (
        high_reg
        and f.spectral_contrast_midhigh < 18.0
        and (
            (f.gain_score >= 4.4 and sat_idx >= 4.6)
            or (f.median_f0_hz >= 340.0 and f.mid_hump_ratio_db >= 2.0 and f.gain_score >= 4.2)
        )
    )
    # Case B: Centered/mono arena singing lead drenched in sustain/hall reverb or lead delay (e.g., Beyond / Slash)
    is_arena_singing_lead = (
        (f.rt60_proxy_sec >= 3.2 or (has_genuine_delay and sat_idx >= 5.4))
        and f.stereo_width <= 0.30
        and sat_idx >= 5.5
        and sat_idx < 8.4
        and f.gain_score >= 4.5
        and f.spectral_contrast_midhigh <= 17.2
        and lt_hi <= -7.0
    )

    if is_high_reg_solo or is_arena_singing_lead:
        # Exclude wide stereo twin-guitar J-Rock rhythm (high f0 strumming with wide stereo_width >= 0.45)
        if not (f.stereo_width >= 0.45 and f.mid_hump_ratio_db < -4.0):
            return BranchDecision(
                branch_id="branch_lead_solo",
                candidate_ids=("singing_lead_solo_delay", "smooth_neck_liquid_solo"),
                sat_idx=sat_idx,
                reason="歌唱感主音 / 高把位 Solo 分支",
            )

    # 4. High-Gain Metal / Heavy Grunge Distortion Branch
    # Captures BOTH tight modern drop-tuned metal (high gain + high flatness) AND dynamic heavy
    # grunge power chords (flatness >= 0.25 + crushed contrast <= 13.7), while keeping Marshall J-Rock
    # Crunch (contrast ~ 14.0+) in Crunch Rock.
    is_high_gain_metal = (
        (
            sat_idx >= 8.2
            and f.gain_score >= 5.8
            and f.spectral_flatness_midhigh >= 0.22
            and f.spectral_contrast_midhigh <= 13.7
        )
        or (f.gain_score >= 6.45 and sat_idx >= 7.4 and f.spectral_contrast_midhigh <= 13.9)
    )
    if is_high_gain_metal:
        return BranchDecision(
            branch_id="branch_high_gain_metal",
            candidate_ids=("modern_high_gain_tight", "scooped_mid_thrash_metal", "ts_boosted_rock_rhythm"),
            sat_idx=sat_idx,
            reason=f"现代高增益金属/重失真分支 (sat={sat_idx:.1f}, gain={f.gain_score:.1f})",
        )

    # 5. Clean / Warm Ballad / Funk / Neo-Soul Branch
    # Unmistakably clean harmonic valleys OR low saturation + low flatness + moderate gain
    is_clean_regime = (
        (f.spectral_contrast_midhigh >= 18.8 and f.spectral_flatness_midhigh < 0.045)
        or (sat_idx < 5.3 and f.gain_score < 4.75)
        or (sat_idx < 6.0 and f.gain_score < 4.82 and f.spectral_flatness_midhigh < 0.095)
    )
    if is_clean_regime:
        return BranchDecision(
            branch_id="branch_clean",
            candidate_ids=(
                "fender_glassy_clean",
                "jrock_warm_ballad_clean",
                "jazz_warm_neck_clean",
                "funk_tight_comp_clean",
                "blues_edge_of_breakup",
            ),
            sat_idx=sat_idx,
            reason=f"清音/抒情/Funk/Neo-Soul 分支 (sat={sat_idx:.1f}, gain={f.gain_score:.1f})",
        )

    # 6. Overdrive / Classic Rock Crunch / J-Rock Rhythm Branch (Default Mid-Saturation Regime)
    return BranchDecision(
        branch_id="branch_crunch_rock",
        candidate_ids=(
            "jrock_mild_overdrive",
            "vox_indie_jrock_crunch",
            "british_classic_rock_crunch",
            "ts_boosted_rock_rhythm",
            "blues_edge_of_breakup",
        ),
        sat_idx=sat_idx,
        reason=f"经典摇滚 Crunch / 日摇过载分支 (sat={sat_idx:.1f}, gain={f.gain_score:.1f})",
    )


def score_candidate_in_branch(
    branch: BranchDecision,
    anchor_id: str,
    seg_dsp: DSPFeatures,
    ref_dsp: DSPFeatures,
) -> float:
    """Stage-2 Branch-Specialized Acoustic Distance Scoring.

    Uses branch-specific physical dimensions (and domain-shift-resistant spectral features)
    rather than one flat global L2 norm.
    """
    q_lt = seg_dsp.ltas_bands_db
    r_lt = ref_dsp.ltas_bands_db
    q_sat = branch.sat_idx
    r_sat = compute_harmonic_saturation_index(ref_dsp)

    if branch.branch_id == "branch_clean":
        # Clean branch specializes in brightness/warmth tilt, dynamic punch, and dry vs lush reverb
        q_vec = np.array(
            [
                seg_dsp.gain_score * 1.4,
                q_sat * 0.55,
                seg_dsp.crest_factor_db * 0.45,
                q_lt["high_2000_5000"] * 0.42,
                q_lt["low_80_250"] * 0.18,
                min(seg_dsp.rt60_proxy_sec, 3.5) * 0.45,
            ],
            dtype=np.float64,
        )
        r_vec = np.array(
            [
                ref_dsp.gain_score * 1.4,
                r_sat * 0.55,
                ref_dsp.crest_factor_db * 0.45,
                r_lt["high_2000_5000"] * 0.42,
                r_lt["low_80_250"] * 0.18,
                min(ref_dsp.rt60_proxy_sec, 3.5) * 0.45,
            ],
            dtype=np.float64,
        )
        dist = float(np.linalg.norm(q_vec - r_vec))

        # Funk tight-comp clean requires dry percussive rhythm (not lush ballad reverb or dark jazz!)
        if anchor_id == "funk_tight_comp_clean":
            if seg_dsp.rt60_proxy_sec > 2.2 or q_lt["high_2000_5000"] < -9.5:
                dist += 2.6
            elif seg_dsp.rt60_proxy_sec <= 1.2 and seg_dsp.crest_factor_db >= 12.5:
                dist -= 1.2

        # Warm rolled-off highs strongly favor warm ballad/jazz neck clean
        if q_lt["high_2000_5000"] <= -11.0 and anchor_id in ("jazz_warm_neck_clean", "jrock_warm_ballad_clean"):
            dist -= 1.0
        # Bright glassy single-coil with reverb favors Fender Glassy Clean / Blues Edge
        if q_lt["high_2000_5000"] > -9.5 and seg_dsp.rt60_proxy_sec >= 1.5 and anchor_id == "fender_glassy_clean":
            dist -= 0.9
        # Avoid classifying genuinely clean passages (gain < 3.7) as Overdrive/Breakup
        if seg_dsp.gain_score < 3.7 and anchor_id == "blues_edge_of_breakup":
            dist += 1.4
        return dist

    if branch.branch_id == "branch_ambient_fx":
        q_vec = np.array(
            [
                q_sat * 0.9,
                seg_dsp.gain_score * 1.1,
                min(seg_dsp.rt60_proxy_sec, 4.0) * 0.5,
                (3.0 if seg_dsp.delay_detected else 0.0),
                seg_dsp.chorus_score * 1.5,
            ],
            dtype=np.float64,
        )
        r_vec = np.array(
            [
                r_sat * 0.9,
                ref_dsp.gain_score * 1.1,
                min(ref_dsp.rt60_proxy_sec, 4.0) * 0.5,
                (3.0 if ref_dsp.delay_detected else 0.0),
                ref_dsp.chorus_score * 1.5,
            ],
            dtype=np.float64,
        )
        dist = float(np.linalg.norm(q_vec - r_vec))
        if anchor_id == "ambient_dotted8_clean" and not seg_dsp.delay_detected:
            dist += 1.8
        if anchor_id == "shoegaze_wall_fuzz" and q_sat < 8.0:
            dist += 2.2
        return dist

    if branch.branch_id == "branch_lead_solo":
        # Lead solo branch ignores low-end bass bleed & focuses on upper-mid brightness vs smooth dark neck
        q_vec = np.array(
            [
                q_sat * 0.7,
                seg_dsp.gain_score * 1.0,
                q_lt["high_2000_5000"] * 0.50,
                q_lt["high_mid_700_2000"] * 0.35,
            ],
            dtype=np.float64,
        )
        r_vec = np.array(
            [
                r_sat * 0.7,
                ref_dsp.gain_score * 1.0,
                r_lt["high_2000_5000"] * 0.50,
                r_lt["high_mid_700_2000"] * 0.35,
            ],
            dtype=np.float64,
        )
        dist = float(np.linalg.norm(q_vec - r_vec))
        if anchor_id == "singing_lead_solo_delay" and (
            q_lt["high_2000_5000"] >= -12.5 or seg_dsp.mid_hump_ratio_db >= 0.0 or seg_dsp.delay_detected
        ):
            dist -= 0.9
        if anchor_id == "smooth_neck_liquid_solo" and q_lt["high_2000_5000"] < -12.5:
            dist -= 0.9
        return dist

    if branch.branch_id == "branch_high_gain_metal":
        # High-gain branch distinguishes tight modern rectifier vs scooped-mid thrash vs TS-boosted rock
        q_vec = np.array(
            [
                q_sat * 0.9,
                seg_dsp.gain_score * 1.2,
                q_lt["high_2000_5000"] * 0.35,
                q_lt["low_80_250"] * 0.25,
                seg_dsp.low_tightness_db * 0.22,
                seg_dsp.mid_hump_ratio_db * 0.28,
            ],
            dtype=np.float64,
        )
        r_vec = np.array(
            [
                r_sat * 0.9,
                ref_dsp.gain_score * 1.2,
                r_lt["high_2000_5000"] * 0.35,
                r_lt["low_80_250"] * 0.25,
                ref_dsp.low_tightness_db * 0.22,
                ref_dsp.mid_hump_ratio_db * 0.28,
            ],
            dtype=np.float64,
        )
        dist = float(np.linalg.norm(q_vec - r_vec))
        if anchor_id == "scooped_mid_thrash_metal" and (
            seg_dsp.mid_hump_ratio_db > -5.5 or q_lt["low_80_250"] < 4.5
        ):
            dist += 1.6
        if anchor_id == "modern_high_gain_tight" and seg_dsp.low_tightness_db <= 2.0:
            dist -= 0.8
        if anchor_id == "ts_boosted_rock_rhythm" and seg_dsp.mid_hump_ratio_db < 1.0:
            dist += 1.2
        return dist

    # Default: branch_crunch_rock (Classic Marshall Crunch / Vox J-Rock / Mild Overdrive / TS Boosted)
    # Downweight Demucs-biased mid_hump offset; focus on saturation level, brightness, and low-end weight
    q_vec = np.array(
        [
            q_sat * 1.15,
            seg_dsp.gain_score * 1.35,
            (20.0 - seg_dsp.spectral_contrast_midhigh) * 0.35,
            q_lt["high_2000_5000"] * 0.38,
            q_lt["low_80_250"] * 0.24,
        ],
        dtype=np.float64,
    )
    r_vec = np.array(
        [
            r_sat * 1.15,
            ref_dsp.gain_score * 1.35,
            (20.0 - ref_dsp.spectral_contrast_midhigh) * 0.35,
            r_lt["high_2000_5000"] * 0.38,
            r_lt["low_80_250"] * 0.24,
        ],
        dtype=np.float64,
    )
    dist = float(np.linalg.norm(q_vec - r_vec))
    # Bright crisp chimey J-Rock (low bass, crisp highs) favors Vox/Indie J-Rock Crunch
    if anchor_id == "vox_indie_jrock_crunch" and q_lt["low_80_250"] <= 3.0 and q_lt["high_2000_5000"] >= -6.5:
        dist -= 0.85
    # Fuller low-end + true rock saturation favors Marshall British Classic Rock Crunch
    if anchor_id == "british_classic_rock_crunch" and (
        seg_dsp.spectral_flatness_midhigh >= 0.14 or (q_lt["low_80_250"] >= 3.2 and seg_dsp.gain_score >= 5.2)
    ):
        dist -= 0.85
    # TS-boosted requires genuine mid hump
    if anchor_id == "ts_boosted_rock_rhythm" and seg_dsp.mid_hump_ratio_db < 1.5:
        dist += 1.1
    return dist
