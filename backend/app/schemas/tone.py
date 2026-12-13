from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


PickupConfig = Literal["SSS", "HSS", "HH", "P90"]
GearType = Literal["practice_amp", "entry_multi_fx", "amp_sim", "pedalboard"]


class GearProfile(BaseModel):
    guitar_pickup_config: PickupConfig = "SSS"
    gear_type: GearType = "entry_multi_fx"
    gear_model_hint: Optional[str] = None


class DSPFeatures(BaseModel):
    active_ratio: float = Field(..., description="Proportion of active guitar frames in segment")
    rms_db: float = Field(..., description="Active RMS level in dBFS")
    crest_factor_db: float = Field(..., description="Mean local crest factor around note attacks (dB)")
    onset_attack_slope: float = Field(..., description="Normalized initial attack sharpness")
    onset_peak_iqr_db: float = Field(..., description="IQR of consecutive onset peak levels (dB)")
    spectral_contrast_mean: float = Field(..., description="Overall spectral peak-to-valley contrast (dB)")
    spectral_contrast_midhigh: float = Field(..., description="Mid-high 500Hz-4kHz spectral contrast (dB)")
    spectral_flatness_midhigh: float = Field(..., description="1kHz-5kHz spectral flatness (0-1)")
    sustain_decay_db_per_sec: float = Field(..., description="Post-onset decay slope in dB/sec (more negative = faster decay)")
    gain_score: float = Field(..., ge=0.0, le=10.0, description="Estimated distortion/gain intensity (0-10)")
    ltas_bands_db: Dict[str, float] = Field(..., description="Zero-centered Long-Term Average Spectrum bands in dB")
    mid_hump_ratio_db: float = Field(..., description="E(700-1400Hz) - E(300-600Hz) in dB")
    low_tightness_db: float = Field(..., description="E(80-160Hz) - E(250-1200Hz) in dB (lower = tighter low end)")
    median_f0_hz: float = Field(..., description="Median fundamental pitch Hz for register compensation")
    rt60_proxy_sec: float = Field(..., description="Estimated reverb tail decay time in seconds")
    stereo_width: float = Field(..., description="Stereo decorrelation indicator (0=mono, 1=wide)")
    delay_detected: bool = False
    delay_ms: Optional[float] = None
    delay_subdivision: Optional[str] = None
    delay_confidence: float = 0.0
    tremolo_hz: Optional[float] = None
    chorus_score: float = 0.0
    within_song_mid_jump_db: float = 0.0
    within_song_gain_jump: float = 0.0


class GuitarSettings(BaseModel):
    pickup_position: Literal["neck", "neck_middle", "middle", "bridge_middle", "bridge"]
    volume: float = Field(..., ge=0.0, le=10.0)
    tone: float = Field(..., ge=0.0, le=10.0)


class CompressorSettings(BaseModel):
    enabled: bool
    amount: float = Field(0.0, ge=0.0, le=10.0)
    attack: Literal["fast", "medium", "slow"] = "medium"
    reason: str


class BoostSettings(BaseModel):
    enabled: bool
    type: Optional[Literal["clean_boost", "mid_boost_ts", "treble_boost", "klon_style"]] = None
    drive: float = Field(0.0, ge=0.0, le=10.0)
    tone: float = Field(5.0, ge=0.0, le=10.0)
    level: float = Field(5.0, ge=0.0, le=10.0)
    reason: str


class AmpSettings(BaseModel):
    voicing: Literal[
        "american_clean",
        "british_chime",
        "british_crunch",
        "modern_high_gain",
        "fuzz_stack",
        "jazz_solid_state",
    ]
    gain: float = Field(..., ge=0.0, le=10.0)
    bass: float = Field(..., ge=0.0, le=10.0)
    mid: float = Field(..., ge=0.0, le=10.0)
    treble: float = Field(..., ge=0.0, le=10.0)
    presence: float = Field(5.0, ge=0.0, le=10.0)
    eq_reason: str


class ModulationSettings(BaseModel):
    enabled: bool
    type: Optional[Literal["chorus", "tremolo", "phaser", "flanger"]] = None
    rate_hz: Optional[float] = None
    depth: float = Field(0.0, ge=0.0, le=10.0)
    reason: str


class DelaySettings(BaseModel):
    enabled: bool
    type: Optional[Literal["digital", "analog_tape", "slapback"]] = None
    time_ms: Optional[float] = None
    subdivision: Optional[str] = None
    mix: float = Field(0.0, ge=0.0, le=10.0)
    feedback: float = Field(0.0, ge=0.0, le=10.0)
    reason: str


class ReverbSettings(BaseModel):
    enabled: bool
    type: Literal["room", "spring", "plate", "hall", "ambient"] = "room"
    decay: float = Field(0.0, ge=0.0, le=10.0)
    mix: float = Field(0.0, ge=0.0, le=10.0)
    reason: str


class SignalChainRecipe(BaseModel):
    guitar: GuitarSettings
    compressor: CompressorSettings
    boost: BoostSettings
    amp: AmpSettings
    modulation: ModulationSettings
    delay: DelaySettings
    reverb: ReverbSettings


class GearAdaptedAdvice(BaseModel):
    pickup_tip: str
    knob_adjustments: List[str]
    substitution_tips: List[str]
    summary_zh: str


class SegmentAnalysis(BaseModel):
    segment_id: str
    start_sec: float
    end_sec: float
    label_zh: str
    playing_texture: str
    matched_anchor_id: str
    matched_anchor_name: str
    match_score: float
    style_tags: List[str]
    dsp_features: DSPFeatures
    signal_chain: SignalChainRecipe
    gear_advice: GearAdaptedAdvice


class SongAnalysisResult(BaseModel):
    source_file: str
    file_hash: str
    duration_sec: float
    sample_rate: int
    bpm: float
    key_hint: str
    guitar_stem_path: str
    backing_stem_path: str
    gear_profile: GearProfile
    segments: List[SegmentAnalysis]
