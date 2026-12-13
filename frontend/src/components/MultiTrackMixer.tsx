import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Download,
  FileMusic,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  Repeat,
  RotateCcw,
  Sparkles,
  Volume2,
  X,
} from "lucide-react";
import { downloadStemWav } from "../api";
import type { SegmentAnalysis, SeparationMode, StemTrackInfo, TabPage } from "../types";
import { BeatClickTracker } from "../utils/metronome";
import { MultiTrackAudioEngine, type LoadProgress, type TrackGainState } from "../utils/multiTrackEngine";
import { SyncTabViewer } from "./SyncTabViewer";

interface MultiTrackMixerProps {
  resultId: string;
  songTitle: string;
  bpm: number;
  durationSec: number;
  stems: StemTrackInfo[];
  hasFullStems: boolean;
  separationMode: SeparationMode;
  activeSeparationMode?: SeparationMode;
  segments: SegmentAnalysis[];
  selectedSegIdx: number;
  tabs?: TabPage[];
  sourceVideoUrl?: string | null;
  isBusy: boolean;
  onSelectSegment: (idx: number) => void;
  onChangeSeparationMode: (mode: SeparationMode) => void;
  onRequestReseparate: () => void;
  onTimeSync?: (t: number) => void;
}

interface TrackMixState {
  volume: number; // 0..1
  muted: boolean;
  solo: boolean;
}

// Restrained studio DAW track accents (low-glare, high-legibility dark theme)
const STEM_COLORS: Record<string, string> = {
  vocals: "#c76868",
  drums: "#c48447",
  bass: "#b09a4a",
  guitar: "#5a9eb0",
  piano: "#8b72b8",
  other: "#6a7c96",
  backing: "#7d8898",
};

function fmtClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function fmtDb(vol: number, isAudible: boolean): string {
  if (!isAudible || vol <= 0.005) return "-∞ dB";
  const db = 20 * Math.log10(vol);
  return `${db >= -0.05 ? "0.0" : db.toFixed(1)} dB`;
}

/**
 * Memoized static SVG waveform layer — NEVER re-renders during 60fps playback.
 * Only updates when this specific stem's peaks, volume, or mute/solo changes.
 */
const StemWaveformSvg = React.memo<{
  peaks: number[];
  color: string;
  volume: number;
  audible: boolean;
}>(({ peaks, color, volume, audible }) => {
  const safePeaks = peaks.length ? peaks : [0.1, 0.2, 0.15];
  const barW = 1000 / safePeaks.length;
  return (
    <svg
      className="mt-wave-svg"
      viewBox="0 0 1000 64"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <line
        x1="0"
        y1="32"
        x2="1000"
        y2="32"
        stroke="rgba(255,255,255,0.06)"
        strokeWidth="1"
      />
      {safePeaks.map((pk, bi) => {
        const h = Math.max(1.2, pk * 27 * volume);
        return (
          <rect
            key={bi}
            x={bi * barW + barW * 0.14}
            y={32 - h}
            width={Math.max(1.0, barW * 0.72)}
            height={h * 2}
            rx="0.6"
            fill={color}
            fillOpacity={audible ? 0.78 : 0.22}
          />
        );
      })}
    </svg>
  );
});
StemWaveformSvg.displayName = "StemWaveformSvg";

export const MultiTrackMixer: React.FC<MultiTrackMixerProps> = ({
  resultId,
  songTitle,
  bpm,
  durationSec,
  stems,
  hasFullStems,
  separationMode,
  activeSeparationMode,
  segments,
  selectedSegIdx,
  tabs,
  sourceVideoUrl,
  isBusy,
  onSelectSegment,
  onChangeSeparationMode,
  onRequestReseparate,
  onTimeSync,
}) => {
  const [mixMap, setMixMap] = useState<Record<string, TrackMixState>>({});
  const [isPlaying, setIsPlaying] = useState(false);
  const [loadState, setLoadState] = useState<LoadProgress>({
    loaded: 0,
    total: stems.length,
    ready: false,
  });
  // Only updated on seek/pause or throttled at 4Hz when SyncTabViewer is open!
  const [tabSyncTime, setTabSyncTime] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [loopSegment, setLoopSegment] = useState(false);
  const [metronomeOn, setMetronomeOn] = useState(false);
  const [loopA, setLoopA] = useState<number | null>(null);
  const [loopB, setLoopB] = useState<number | null>(null);
  const [showTabOverlay, setShowTabOverlay] = useState(false);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [dlError, setDlError] = useState<string | null>(null);

  const engineRef = useRef<MultiTrackAudioEngine | null>(null);
  const rafRef = useRef<number | null>(null);
  const isPlayingRef = useRef(false);
  const loopSegRef = useRef(false);
  const metroRef = useRef(false);
  const showTabRef = useRef(false);
  const loopABRef = useRef<{ a: number | null; b: number | null }>({ a: null, b: null });
  const beatTrackerRef = useRef<BeatClickTracker>(new BeatClickTracker());
  const selectedSegRef = useRef<SegmentAnalysis | null>(segments[selectedSegIdx] ?? null);
  const onTimeSyncRef = useRef(onTimeSync);
  const durationRef = useRef(durationSec);

  // Direct DOM refs for zero-React-render 60fps GPU playhead + clock updates
  const rulerRailRef = useRef<HTMLDivElement | null>(null);
  const laneRailRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const clockTextRef = useRef<HTMLSpanElement | null>(null);
  const lastClockWholeSecRef = useRef(-1);
  const lastTabSyncMsRef = useRef(0);

  onTimeSyncRef.current = onTimeSync;
  durationRef.current = durationSec;

  useEffect(() => {
    loopSegRef.current = loopSegment;
  }, [loopSegment]);

  useEffect(() => {
    metroRef.current = metronomeOn;
    if (!metronomeOn) beatTrackerRef.current.reset();
  }, [metronomeOn]);

  useEffect(() => {
    showTabRef.current = showTabOverlay;
    if (showTabOverlay && engineRef.current) {
      setTabSyncTime(engineRef.current.getCurrentTime());
    }
  }, [showTabOverlay]);

  useEffect(() => {
    loopABRef.current = { a: loopA, b: loopB };
  }, [loopA, loopB]);

  useEffect(() => {
    selectedSegRef.current = segments[selectedSegIdx] ?? null;
  }, [segments, selectedSegIdx]);

  /**
   * Push GPU transform directly to ruler + all 6 lane playhead rails (0 React re-renders, 0 layout reflow).
   */
  const paintPlayheadDom = useCallback((sec: number, forceClock = false) => {
    const dur = Math.max(durationRef.current, engineRef.current?.getDuration() || 0, 0.001);
    const pct = Math.min(100, Math.max(0, (sec / dur) * 100));
    const transformVal = `translate3d(${pct.toFixed(4)}%, 0, 0)`;

    if (rulerRailRef.current) {
      rulerRailRef.current.style.transform = transformVal;
    }
    const rails = laneRailRefs.current;
    for (const key in rails) {
      const el = rails[key];
      if (el) el.style.transform = transformVal;
    }

    const whole = Math.max(0, Math.floor(sec));
    if (forceClock || whole !== lastClockWholeSecRef.current) {
      lastClockWholeSecRef.current = whole;
      if (clockTextRef.current) {
        clockTextRef.current.textContent = `${fmtClock(sec)} / ${fmtClock(dur)}`;
      }
    }
  }, []);

  // Build stable key for stems so engine only reloads when actual stem URLs change
  const stemsKey = useMemo(
    () => `${resultId}::${stems.map((s) => `${s.id}=${s.audio_url}`).join("|")}`,
    [resultId, stems]
  );

  // Initialize / reload sample-accurate Web Audio engine whenever song or stems change
  useEffect(() => {
    const initial: Record<string, TrackMixState> = {};
    const initialGain: Record<string, TrackGainState> = {};
    for (const st of stems) {
      initial[st.id] = { volume: 1.0, muted: false, solo: false };
      initialGain[st.id] = { volume: 1.0, audible: true };
    }
    setMixMap(initial);
    setIsPlaying(false);
    isPlayingRef.current = false;
    setTabSyncTime(0);
    setLoopA(null);
    setLoopB(null);
    beatTrackerRef.current.reset();
    setDlError(null);
    lastClockWholeSecRef.current = -1;
    paintPlayheadDom(0, true);

    const engine = new MultiTrackAudioEngine(() => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      isPlayingRef.current = false;
      setIsPlaying(false);
      paintPlayheadDom(durationRef.current, true);
      setTabSyncTime(durationRef.current);
      onTimeSyncRef.current?.(durationRef.current);
    });
    engineRef.current = engine;
    engine.applyMix(initialGain);

    const specs = stems.map((s) => ({ id: s.id, audioUrl: s.audio_url }));
    engine
      .load(specs, durationRef.current, (p) => {
        setLoadState(p);
      })
      .catch(() => {
        // Error already reported via loadState.error
      });

    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      isPlayingRef.current = false;
      engine.dispose();
      if (engineRef.current === engine) {
        engineRef.current = null;
      }
    };
  }, [stemsKey, paintPlayheadDom]);

  const anySolo = useMemo(
    () => Object.values(mixMap).some((s) => s.solo),
    [mixMap]
  );

  const isStemAudible = useCallback(
    (id: string): boolean => {
      const st = mixMap[id];
      if (!st) return true;
      if (anySolo) return st.solo && !st.muted;
      return !st.muted;
    },
    [mixMap, anySolo]
  );

  // Smooth click-free GainNode updates on Mute / Solo / Volume change
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const gainUpdate: Record<string, TrackGainState> = {};
    for (const st of stems) {
      const state = mixMap[st.id] ?? { volume: 1.0, muted: false, solo: false };
      const audible = anySolo ? state.solo && !state.muted : !state.muted;
      gainUpdate[st.id] = { volume: state.volume, audible };
    }
    engine.applyMix(gainUpdate);
  }, [mixMap, anySolo, stems]);

  // Update playback rate (1.0x = Web Audio sample-locked, <1.0x = pitch-preserved PLL slow-down)
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    void engine.setPlaybackRate(playbackRate);
  }, [playbackRate]);

  const pauseAll = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    const engine = engineRef.current;
    if (engine) {
      const t = engine.getCurrentTime();
      engine.pause();
      paintPlayheadDom(t, true);
      setTabSyncTime(t);
      onTimeSyncRef.current?.(t);
    }
    isPlayingRef.current = false;
    setIsPlaying(false);
  }, [paintPlayheadDom]);

  const seekAll = useCallback(
    (sec: number) => {
      const dur = Math.max(durationRef.current, engineRef.current?.getDuration() || 0);
      const clamped = Math.max(0, Math.min(dur || sec, sec));
      engineRef.current?.seek(clamped);
      beatTrackerRef.current.reset();
      paintPlayheadDom(clamped, true);
      setTabSyncTime(clamped);
      onTimeSyncRef.current?.(clamped);
    },
    [paintPlayheadDom]
  );

  // Zero-React-render 60fps GPU playhead loop + A-B loop + metronome + slow-mode PLL
  const startVisualLoop = useCallback(() => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    const tick = (nowMs: number) => {
      if (!isPlayingRef.current) return;
      const engine = engineRef.current;
      if (!engine) return;

      // Gentle PLL drift lock only if in pitch-preserving slow-down mode (<1.0x)
      if (engine.tickSlowPll()) {
        return;
      }

      let t = engine.getCurrentTime();

      // Free A-B loop takes priority over segment loop
      const ab = loopABRef.current;
      const seg = selectedSegRef.current;
      if (ab.a !== null && ab.b !== null && ab.b > ab.a + 0.3 && t >= ab.b) {
        engine.seek(ab.a);
        t = ab.a;
        beatTrackerRef.current.reset();
        if (showTabRef.current) {
          setTabSyncTime(t);
          lastTabSyncMsRef.current = nowMs;
        }
      } else if (loopSegRef.current && seg && t >= seg.end_sec) {
        engine.seek(seg.start_sec);
        t = seg.start_sec;
        beatTrackerRef.current.reset();
        if (showTabRef.current) {
          setTabSyncTime(t);
          lastTabSyncMsRef.current = nowMs;
        }
      }

      // Direct GPU transform update (0 React re-renders!)
      paintPlayheadDom(t);

      // Fire phase-locked Web Audio metronome click
      beatTrackerRef.current.update(t, bpm, metroRef.current, true, 0.42);

      // Only push 4Hz anchor to SyncTabViewer when the同屏看谱 overlay is actually open
      if (showTabRef.current && nowMs - lastTabSyncMsRef.current >= 240) {
        lastTabSyncMsRef.current = nowMs;
        setTabSyncTime(t);
      }

      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [bpm, paintPlayheadDom]);

  const togglePlay = async () => {
    if (isPlayingRef.current) {
      pauseAll();
      return;
    }
    const engine = engineRef.current;
    if (!engine || stems.length === 0) return;

    await engine.play();
    if (!engine.isPlaying()) return;
    isPlayingRef.current = true;
    setIsPlaying(true);
    const t = engine.getCurrentTime();
    paintPlayheadDom(t, true);
    if (showTabRef.current) {
      setTabSyncTime(t);
    }
    startVisualLoop();
  };

  const patchTrack = (id: string, partial: Partial<TrackMixState>) => {
    setMixMap((prev) => ({
      ...prev,
      [id]: { ...(prev[id] ?? { volume: 1.0, muted: false, solo: false }), ...partial },
    }));
  };

  const applyPreset = (
    preset: "all" | "only_guitar" | "no_guitar" | "guitar_drums" | "drums_bass" | "no_vocals"
  ) => {
    setMixMap(() => {
      const next: Record<string, TrackMixState> = {};
      for (const st of stems) {
        if (preset === "all") {
          next[st.id] = { volume: 1.0, muted: false, solo: false };
        } else if (preset === "only_guitar") {
          next[st.id] = { volume: 1.0, muted: false, solo: st.id === "guitar" };
        } else if (preset === "no_guitar") {
          next[st.id] = { volume: 1.0, muted: st.id === "guitar", solo: false };
        } else if (preset === "guitar_drums") {
          next[st.id] = { volume: 1.0, muted: false, solo: st.id === "guitar" || st.id === "drums" };
        } else if (preset === "drums_bass") {
          next[st.id] = { volume: 1.0, muted: false, solo: st.id === "drums" || st.id === "bass" };
        } else {
          next[st.id] = { volume: 1.0, muted: st.id === "vocals", solo: false };
        }
      }
      return next;
    });
  };

  const handleDownloadStem = async (st: StemTrackInfo) => {
    setDownloadingId(st.id);
    setDlError(null);
    try {
      await downloadStemWav(st.download_url, `${songTitle}_${st.label_zh}.wav`);
    } catch (err) {
      setDlError(err instanceof Error ? err.message : "下载单轨失败");
    } finally {
      setDownloadingId(null);
    }
  };

  const handleLaneClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const dur = Math.max(durationSec, engineRef.current?.getDuration() || 0);
    seekAll(frac * dur);
  };

  // Time ruler ticks every 30s (or 15s for short clips)
  const rulerTicks = useMemo(() => {
    const step = durationSec <= 90 ? 15 : 30;
    const out: Array<{ sec: number; pct: number }> = [];
    for (let t = 0; t <= durationSec; t += step) {
      out.push({ sec: t, pct: durationSec > 0 ? (t / durationSec) * 100 : 0 });
    }
    return out;
  }, [durationSec]);

  const hasTabs = Boolean(tabs && tabs.length > 0);
  const isDecoding = !loadState.ready && !loadState.error && stems.length > 0;

  return (
    <section className="multitrack-shell">
      {/* Top DAW Mixer Toolbar */}
      <div className="mt-toolbar">
        <div className="mt-transport-left">
          <button
            type="button"
            className="btn-primary"
            onClick={togglePlay}
            disabled={stems.length === 0}
          >
            {isDecoding && !isPlaying ? (
              <Loader2 size={15} className="spin" />
            ) : isPlaying ? (
              <Pause size={15} />
            ) : (
              <Play size={15} />
            )}
            <span>
              {isPlaying
                ? "暂停"
                : isDecoding
                ? `载入中 ${loadState.loaded}/${loadState.total}`
                : "播放分轨"}
            </span>
          </button>
          <span ref={clockTextRef} className="time-readout mono">
            {fmtClock(tabSyncTime)} / {fmtClock(durationSec)}
          </span>
          <button
            type="button"
            className={`btn-ghost compact ${loopSegment ? "is-active" : ""}`}
            onClick={() => setLoopSegment((v) => !v)}
            title="循环播放当前选中的音色段落"
          >
            <Repeat size={13} />
            <span>
              {loopSegment && segments[selectedSegIdx]
                ? `循环 ${segments[selectedSegIdx].segment_id}`
                : "段循环"}
            </span>
          </button>
          <select
            className="studio-select compact mono"
            value={playbackRate}
            onChange={(e) => setPlaybackRate(Number(e.target.value))}
            aria-label="多轨播放速度"
          >
            <option value={0.6}>0.6x</option>
            <option value={0.75}>0.75x</option>
            <option value={0.85}>0.85x</option>
            <option value={1.0}>1.0x</option>
          </select>
          <button
            type="button"
            className={`btn-ghost compact ${metronomeOn ? "is-metro-on" : ""}`}
            onClick={() => setMetronomeOn((v) => !v)}
            title={`开启后按 ${Math.round(bpm * playbackRate)} BPM 同步发出节拍器响声`}
          >
            <Volume2 size={13} />
            <span>{metronomeOn ? "节拍器开" : "节拍器"}</span>
          </button>
          <div className="ab-loop-group" role="group" aria-label="自由 A-B 区间复读">
            <button
              type="button"
              className={`ab-btn mono ${loopA !== null ? "is-set" : ""}`}
              onClick={() => {
                const nowT = engineRef.current?.getCurrentTime() ?? 0;
                setLoopA(nowT);
                if (loopB !== null && loopB <= nowT + 0.3) setLoopB(null);
              }}
              title="将当前播放点设为循环起点 A"
            >
              {loopA !== null ? `A ${fmtClock(loopA)}` : "设A"}
            </button>
            <button
              type="button"
              className={`ab-btn mono ${loopB !== null ? "is-set" : ""}`}
              disabled={loopA === null}
              onClick={() => {
                const nowT = engineRef.current?.getCurrentTime() ?? 0;
                if (loopA !== null && nowT > loopA + 0.3) {
                  setLoopB(nowT);
                  seekAll(loopA);
                }
              }}
              title="将当前播放点设为循环终点 B 并立即进入 A-B 复读"
            >
              {loopB !== null ? `B ${fmtClock(loopB)}` : "设B"}
            </button>
            {(loopA !== null || loopB !== null) && (
              <button
                type="button"
                className="ab-btn"
                onClick={() => {
                  setLoopA(null);
                  setLoopB(null);
                }}
                title="清除 A-B 区间循环"
                aria-label="清除 A-B 循环"
              >
                <X size={11} />
              </button>
            )}
          </div>
        </div>

        <div className="mt-presets">
          <button type="button" className="clip-pill" onClick={() => applyPreset("all")}>
            <RotateCcw size={11} style={{ marginRight: 4, verticalAlign: "-1px" }} />
            全轨
          </button>
          <button type="button" className="clip-pill" onClick={() => applyPreset("only_guitar")}>
            仅吉他
          </button>
          <button type="button" className="clip-pill" onClick={() => applyPreset("no_guitar")}>
            消吉他跟弹
          </button>
          {hasFullStems && (
            <>
              <button type="button" className="clip-pill" onClick={() => applyPreset("guitar_drums")}>
                吉他+鼓组
              </button>
              <button type="button" className="clip-pill" onClick={() => applyPreset("drums_bass")}>
                鼓+贝斯
              </button>
              <button type="button" className="clip-pill" onClick={() => applyPreset("no_vocals")}>
                去人声伴奏
              </button>
            </>
          )}
          {hasTabs && (
            <button
              type="button"
              className={`clip-pill ${showTabOverlay ? "is-active" : ""}`}
              onClick={() => setShowTabOverlay((v) => !v)}
              title="在多轨分轨台下方同时展开同步六线谱"
            >
              <FileMusic size={12} style={{ marginRight: 4, verticalAlign: "-2px" }} />
              {showTabOverlay ? "收起同步谱面" : "同屏看谱"}
            </button>
          )}
        </div>
      </div>

      {/* Upgrade callout if song only has legacy 2-stem cache (Guitar + Backing) */}
      {!hasFullStems && (
        <div className="mt-upgrade-banner">
          <div className="mt-upgrade-text">
            <Sparkles size={15} />
            <span>
              当前曲目仅缓存了旧版双轨（吉他 + 其余伴奏）。点击右侧按钮执行 <strong>6 轨高精分离</strong>，即可独立控制<strong>人声、鼓组、贝斯、吉他、钢琴、其他</strong>六条音轨。
            </span>
          </div>
          <div className="mt-upgrade-actions">
            <select
              className="studio-select compact"
              value={separationMode}
              onChange={(e) => onChangeSeparationMode(e.target.value as SeparationMode)}
              aria-label="6 轨分离引擎"
            >
              <option value="roformer_cascade">高精级联 (最强抗人声)</option>
              <option value="bs_roformer_sw">BS-RoFormer-SW (6轨均衡)</option>
              <option value="htdemucs_6s">Demucs 6轨 (极速)</option>
            </select>
            <button
              type="button"
              className="btn-primary compact"
              onClick={onRequestReseparate}
              disabled={isBusy}
            >
              <RefreshCw size={13} />
              <span>6 轨高精分离</span>
            </button>
          </div>
        </div>
      )}

      {(dlError || loadState.error) && (
        <div className="inline-error">{dlError || loadState.error}</div>
      )}

      {/* Main DAW Multi-Track Matrix (Left Mixer Controls | Right Synced Waveform Lanes) */}
      <div className="mt-board">
        {/* Shared Header Row: Mixer Title + Time Ruler & Segment Markers */}
        <div className="mt-ruler-row">
          <div className="mt-header-cell">
            <span className="mt-board-title">混音台 · {stems.length} 轨</span>
            <span
              className="mt-engine-pill"
              title={
                Math.abs(playbackRate - 1.0) <= 0.01
                  ? "Web Audio 采样级硬件同步（0ms 漂移）"
                  : "变速不变调练习模式（平滑 PLL 锁相）"
              }
            >
              {activeSeparationMode === "roformer_cascade"
                ? "BS-RoFormer 级联"
                : activeSeparationMode === "bs_roformer_sw"
                ? "BS-RoFormer-SW"
                : "Demucs"}
            </span>
          </div>
          <div className="mt-ruler-track" onClick={handleLaneClick}>
            {/* Tone segment markers along top */}
            {segments.map((seg, idx) => {
              const leftPct = durationSec > 0 ? (seg.start_sec / durationSec) * 100 : 0;
              const widthPct = durationSec > 0 ? ((seg.end_sec - seg.start_sec) / durationSec) * 100 : 0;
              return (
                <button
                  key={seg.segment_id}
                  type="button"
                  className={`mt-seg-chip ${idx === selectedSegIdx ? "is-selected" : ""}`}
                  style={{ left: `${leftPct}%`, width: `${Math.max(widthPct, 2)}%` }}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    onSelectSegment(idx);
                    seekAll(seg.start_sec);
                  }}
                  title={`${seg.segment_id} · ${seg.matched_anchor_name} (${fmtClock(seg.start_sec)}-${fmtClock(seg.end_sec)})`}
                >
                  <span>{seg.segment_id}</span>
                </button>
              );
            })}
            {/* Time ruler ticks */}
            <div className="mt-ruler-ticks">
              {rulerTicks.map((tk) => (
                <span
                  key={tk.sec}
                  className="mt-tick mono"
                  style={{ left: `${tk.pct}%` }}
                >
                  {fmtClock(tk.sec)}
                </span>
              ))}
            </div>
            {loopA !== null && loopB !== null && loopB > loopA && durationSec > 0 && (
              <div
                className="ab-loop-region"
                style={{
                  left: `${(loopA / durationSec) * 100}%`,
                  width: `${((loopB - loopA) / durationSec) * 100}%`,
                }}
              />
            )}
            <div ref={rulerRailRef} className="mt-playhead-rail">
              <div className="mt-playhead-cap" />
            </div>
          </div>
        </div>

        {/* Stem Lanes */}
        <div className="mt-lanes-body">
          {stems.map((st) => {
            const stState = mixMap[st.id] ?? { volume: 1.0, muted: false, solo: false };
            const audible = isStemAudible(st.id);
            const color = STEM_COLORS[st.id] ?? "#6a7c96";

            return (
              <div
                key={st.id}
                className={`mt-track-row ${audible ? "is-audible" : "is-dimmed"}`}
              >
                {/* Left Mixer Strip */}
                <div className="mt-track-controls">
                  <div className="mt-track-meta">
                    <span className="mt-color-dot" style={{ backgroundColor: color }} />
                    <span className="mt-track-name">{st.label_zh}</span>
                    {st.energy_pct > 0 && (
                      <span className="mt-energy-pct mono">{st.energy_pct}%</span>
                    )}
                    <div className="mt-ms-btns">
                      <button
                        type="button"
                        className={`mt-ms-btn mt-mute ${stState.muted ? "is-on" : ""}`}
                        onClick={() => patchTrack(st.id, { muted: !stState.muted })}
                        title={`静音 ${st.label_zh} (Mute)`}
                      >
                        M
                      </button>
                      <button
                        type="button"
                        className={`mt-ms-btn mt-solo ${stState.solo ? "is-on" : ""}`}
                        onClick={() => patchTrack(st.id, { solo: !stState.solo })}
                        title={`独奏 ${st.label_zh} (Solo，支持多轨同时独奏)`}
                      >
                        S
                      </button>
                      <button
                        type="button"
                        className="mt-ms-btn mt-dl"
                        disabled={downloadingId === st.id}
                        onClick={() => handleDownloadStem(st)}
                        title={`导出下载 ${st.label_zh} 分轨 WAV`}
                      >
                        <Download size={11} />
                      </button>
                    </div>
                  </div>

                  <div className="mt-fader-row">
                    <input
                      type="range"
                      className="mt-fader"
                      min={0}
                      max={100}
                      value={Math.round(stState.volume * 100)}
                      onChange={(e) =>
                        patchTrack(st.id, { volume: Number(e.target.value) / 100 })
                      }
                      style={{ accentColor: color }}
                      aria-label={`${st.label_zh} 音量`}
                    />
                    <span className="mt-db-readout mono">
                      {fmtDb(stState.volume, audible)}
                    </span>
                  </div>
                </div>

                {/* Right Synchronized Mirrored Waveform Lane (Memoized SVG + GPU Playhead) */}
                <div className="mt-wave-lane" onClick={handleLaneClick}>
                  <StemWaveformSvg
                    peaks={st.peaks || []}
                    color={color}
                    volume={stState.volume}
                    audible={audible}
                  />
                  <div
                    className="mt-playhead-rail"
                    ref={(el) => {
                      laneRailRefs.current[st.id] = el;
                    }}
                  >
                    <div className="mt-playhead-line" />
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Optional Synchronized TAB Viewer right below the multi-track mixer (for play-along!) */}
      {showTabOverlay && hasTabs && tabs && (
        <div className="mt-tab-dock">
          <SyncTabViewer
            resultId={resultId}
            songTitle={songTitle}
            bpm={bpm}
            pages={tabs}
            segments={segments}
            currentTime={tabSyncTime}
            isPlaying={isPlaying}
            playbackRate={playbackRate}
            sourceVideoUrl={sourceVideoUrl}
            onSeek={seekAll}
          />
        </div>
      )}
    </section>
  );
};
