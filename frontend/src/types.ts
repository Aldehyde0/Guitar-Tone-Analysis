export type PickupConfig = "SSS" | "HSS" | "HH" | "P90";
export type GearType = "practice_amp" | "entry_multi_fx" | "amp_sim" | "pedalboard";
export type SeparationMode = "roformer_cascade" | "bs_roformer_sw" | "htdemucs_6s";

export interface GearProfile {
  guitar_pickup_config: PickupConfig;
  gear_type: GearType;
  gear_model_hint?: string | null;
}

export interface DSPFeatures {
  active_ratio: number;
  rms_db: number;
  crest_factor_db: number;
  onset_attack_slope: number;
  onset_peak_iqr_db: number;
  spectral_contrast_mean: number;
  spectral_contrast_midhigh: number;
  spectral_flatness_midhigh: number;
  sustain_decay_db_per_sec: number;
  gain_score: number;
  ltas_bands_db: Record<string, number>;
  mid_hump_ratio_db: number;
  low_tightness_db: number;
  median_f0_hz: number;
  rt60_proxy_sec: number;
  stereo_width: number;
  delay_detected: boolean;
  delay_ms?: number | null;
  delay_subdivision?: string | null;
  delay_confidence: number;
  tremolo_hz?: number | null;
  chorus_score: number;
  within_song_mid_jump_db: number;
  within_song_gain_jump: number;
}

export interface SignalChainRecipe {
  guitar: {
    pickup_position: "neck" | "neck_middle" | "middle" | "bridge_middle" | "bridge";
    volume: number;
    tone: number;
  };
  compressor: {
    enabled: boolean;
    amount: number;
    attack: "fast" | "medium" | "slow";
    reason: string;
  };
  boost: {
    enabled: boolean;
    type?: "clean_boost" | "mid_boost_ts" | "treble_boost" | "klon_style" | null;
    drive: number;
    tone: number;
    level: number;
    reason: string;
  };
  amp: {
    voicing: string;
    gain: number;
    bass: number;
    mid: number;
    treble: number;
    presence: number;
    eq_reason: string;
  };
  modulation: {
    enabled: boolean;
    type?: "chorus" | "tremolo" | "phaser" | "flanger" | null;
    rate_hz?: number | null;
    depth: number;
    reason: string;
  };
  delay: {
    enabled: boolean;
    type?: "digital" | "analog_tape" | "slapback" | null;
    time_ms?: number | null;
    subdivision?: string | null;
    mix: number;
    feedback: number;
    reason: string;
  };
  reverb: {
    enabled: boolean;
    type: string;
    decay: number;
    mix: number;
    reason: string;
  };
}

export interface GearAdaptedAdvice {
  pickup_tip: string;
  knob_adjustments: string[];
  substitution_tips: string[];
  summary_zh: string;
}

export interface SegmentAnalysis {
  segment_id: string;
  start_sec: number;
  end_sec: number;
  label_zh: string;
  playing_texture: string;
  matched_anchor_id: string;
  matched_anchor_name: string;
  match_score: number;
  style_tags: string[];
  dsp_features: DSPFeatures;
  signal_chain: SignalChainRecipe;
  gear_advice: GearAdaptedAdvice;
}

export interface TabPage {
  page_id: string;
  start_sec: number;
  end_sec: number;
  keyframe_sec: number;
  image_path: string;
  image_url: string;
  matched_tone_segment?: string | null;
  bar_xs_norm?: number[];
}

export interface StemTrackInfo {
  id: "vocals" | "drums" | "bass" | "guitar" | "piano" | "other" | "backing";
  label_zh: string;
  audio_url: string;
  download_url: string;
  peaks: number[];
  energy_pct: number;
}

export interface ResultPayload {
  result_id: string;
  title: string;
  style_id?: string;
  style_name?: string;
  separation_mode?: SeparationMode;
  separation_label?: string;
  has_full_stems?: boolean;
  stems?: StemTrackInfo[];
  is_video: boolean;
  waveform_peaks?: number[];
  analysis: {
    source_file: string;
    file_hash: string;
    duration_sec: number;
    sample_rate: number;
    bpm: number;
    key_hint: string;
    guitar_stem_path: string;
    backing_stem_path: string;
    gear_profile: GearProfile;
    segments: SegmentAnalysis[];
  };
  media: {
    original_audio_url: string;
    guitar_audio_url: string;
    backing_audio_url: string;
    source_video_url?: string | null;
    diagnostic_plot_url?: string | null;
  };
  tabs?: {
    has_tab_overlay: boolean;
    pages: TabPage[];
    contact_sheet_url?: string | null;
  } | null;
}

export interface StyleCatalogItem {
  style_id: string;
  name_zh: string;
  short_zh: string;
}

export interface AnalyzedLibraryItem {
  result_id: string;
  title: string;
  artist_name?: string;
  search_aliases?: string;
  style_id: string;
  style_name: string;
  duration_sec: number;
  bpm: number;
  key_hint: string;
  segment_count: number;
  primary_tone: string;
  tab_page_count: number;
  tab_thumb_url?: string | null;
  is_curated_8?: boolean;
  is_favorite?: boolean;
}

export interface LibraryResponse {
  styles: StyleCatalogItem[];
  analyzed: AnalyzedLibraryItem[];
  local_files: Array<{
    name: string;
    stem: string;
    path: string;
    size_mb: number;
  }>;
}

export interface JobStatus {
  job_id: string;
  status: "queued" | "separating" | "analyzing" | "extracting_tabs" | "done" | "error";
  progress: number;
  message: string;
  result_id?: string | null;
  error?: string | null;
}

export interface LearnedModelMetrics {
  n_samples: number;
  n_unique_songs: number;
  n_styles: number;
  window_oof_top1_acc: number;
  window_oof_top2_acc: number;
  window_oof_macro_f1: number;
  real_song_majority_acc: number;
}

export interface HealthInfo {
  status: string;
  cuda_available: boolean;
  gpu_name?: string | null;
  learned_model_ready?: boolean;
  learned_model_metrics?: LearnedModelMetrics | null;
}

export type PreviewRiffStyle =
  | "arpeggio_and_chords"
  | "clean_funk"
  | "blues_crunch"
  | "rock_riff"
  | "metal_chug"
  | "lead_solo"
  | "song_guitar";

export type PreviewPickupPosition =
  | "neck"
  | "neck_middle"
  | "middle"
  | "bridge_middle"
  | "bridge";

export type PreviewAmpVoicing =
  | "american_clean"
  | "british_chime"
  | "british_crunch"
  | "modern_high_gain"
  | "fuzz_stack"
  | "jazz_solid_state";

export interface TonePreviewPayload {
  riff_style: PreviewRiffStyle;
  result_id?: string | null;
  segment_start_sec?: number | null;
  segment_end_sec?: number | null;
  pickup_position: PreviewPickupPosition;
  guitar_volume: number;
  guitar_tone: number;
  comp_enabled: boolean;
  comp_amount: number;
  boost_enabled: boolean;
  boost_type: "clean_boost" | "mid_boost_ts" | "treble_boost" | "klon_style";
  boost_drive: number;
  boost_level: number;
  amp_voicing: PreviewAmpVoicing;
  amp_gain: number;
  bass: number;
  mid: number;
  treble: number;
  chorus_enabled: boolean;
  delay_enabled: boolean;
  delay_ms: number;
  delay_mix: number;
  reverb_enabled: boolean;
  reverb_mix: number;
}

export interface UserTonePreset {
  id: string;
  name: string;
  song_hint?: string | null;
  created_at: number;
  params: TonePreviewPayload;
}

export interface AudioTabSystem {
  system_index: number;
  bar_start: number;
  bar_end: number;
  start_sec: number;
  end_sec: number;
  segment_id?: string | null;
  marker?: string | null;
  ascii_lines: string[];
  ascii_tab: string;
}

export interface AudioTabPreview {
  title: string;
  artist?: string;
  key_hint?: string;
  bpm: number;
  duration_sec: number;
  measures_count: number;
  systems_count: number;
  events_detected: number;
  notes_transcribed: number;
  chord_events: number;
  elapsed_sec: number;
  gp5_download_url?: string;
  fret_stats?: {
    min_fret: number;
    max_fret: number;
    median_fret: number;
    pct_within_0_15: number;
  };
  systems: AudioTabSystem[];
}
