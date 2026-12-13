import React, { useEffect, useMemo, useRef } from "react";
import type { SegmentAnalysis } from "../types";

interface WaveformTimelineProps {
  peaks: number[];
  durationSec: number;
  currentTime: number;
  isPlaying?: boolean;
  audioRef?: React.RefObject<HTMLAudioElement | null>;
  segments: SegmentAnalysis[];
  selectedSegIdx: number;
  segColors: string[];
  loopA?: number | null;
  loopB?: number | null;
  onSeek: (sec: number) => void;
  onSelectSegment: (idx: number, startSec: number) => void;
}

function fmt(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

/**
 * Memoized static SVG waveform bars — renders ONLY when peaks or fill token changes.
 * Eliminates all per-frame SVG diffing during playback.
 */
const StaticBarsSvg = React.memo<{
  bars: number[];
  fill: string;
  opacity: number;
}>(({ bars, fill, opacity }) => (
  <svg
    className="daw-wave-svg"
    viewBox={`0 0 ${bars.length * 4} 100`}
    preserveAspectRatio="none"
    aria-hidden="true"
  >
    {bars.map((amp, i) => {
      const barH = Math.max(4, amp * 68);
      const y = 60 - barH * 0.5;
      return (
        <rect
          key={i}
          x={i * 4 + 0.8}
          y={y}
          width={2.4}
          height={barH}
          rx={1}
          fill={fill}
          opacity={opacity}
        />
      );
    })}
  </svg>
));
StaticBarsSvg.displayName = "StaticBarsSvg";

export const WaveformTimeline: React.FC<WaveformTimelineProps> = ({
  peaks,
  durationSec,
  currentTime,
  isPlaying = false,
  audioRef,
  segments,
  selectedSegIdx,
  segColors,
  loopA = null,
  loopB = null,
  onSeek,
  onSelectSegment,
}) => {
  const safeDur = Math.max(durationSec, 1);
  const playheadRailRef = useRef<HTMLDivElement | null>(null);
  const playedClipRef = useRef<HTMLDivElement | null>(null);

  const bars = useMemo(
    () =>
      peaks.length > 10
        ? peaks
        : Array.from({ length: 140 }, (_, i) => 0.2 + 0.35 * Math.abs(Math.sin(i * 0.21))),
    [peaks]
  );

  // Sync GPU playhead & played-wave clip immediately on paused/seeked currentTime changes
  useEffect(() => {
    const pct = Math.max(0, Math.min(100, (currentTime / safeDur) * 100));
    if (playheadRailRef.current) {
      playheadRailRef.current.style.transform = `translate3d(${pct.toFixed(4)}%, 0, 0)`;
    }
    if (playedClipRef.current) {
      playedClipRef.current.style.clipPath = `inset(0 ${(100 - pct).toFixed(4)}% 0 0)`;
    }
  }, [currentTime, safeDur]);

  // 60 fps GPU playhead sweep directly from audioRef (eliminates 4Hz timeupdate stutter!)
  useEffect(() => {
    if (!isPlaying || !audioRef) return;
    let rafId = 0;
    const tick = () => {
      const a = audioRef.current;
      if (a) {
        const pct = Math.max(0, Math.min(100, (a.currentTime / safeDur) * 100));
        if (playheadRailRef.current) {
          playheadRailRef.current.style.transform = `translate3d(${pct.toFixed(4)}%, 0, 0)`;
        }
        if (playedClipRef.current) {
          playedClipRef.current.style.clipPath = `inset(0 ${(100 - pct).toFixed(4)}% 0 0)`;
        }
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, audioRef, safeDur]);

  const handleTrackClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    const targetSec = ratio * safeDur;
    onSeek(targetSec);
    const idx = segments.findIndex((s) => targetSec >= s.start_sec && targetSec <= s.end_sec);
    if (idx >= 0) {
      onSelectSegment(idx, targetSec);
    }
  };

  return (
    <div className="daw-timeline-wrap">
      <div
        className="daw-timeline"
        onClick={handleTrackClick}
        role="slider"
        aria-label="音频波形时间轴"
        aria-valuemin={0}
        aria-valuemax={Math.round(safeDur)}
        aria-valuenow={Math.round(currentTime)}
      >
        {/* Monochrome Low-Saturation Segment Backdrop Zones (Selected uses --color-accent) */}
        <div className="daw-segments-layer">
          {segments.map((seg, i) => {
            const leftPct = (seg.start_sec / safeDur) * 100;
            const widthPct = ((seg.end_sec - seg.start_sec) / safeDur) * 100;
            const isSel = i === selectedSegIdx;
            const shade = isSel ? "var(--color-accent)" : segColors[i % segColors.length];
            return (
              <div
                key={seg.segment_id}
                className={`daw-seg-band ${isSel ? "is-selected" : ""}`}
                style={{
                  left: `${leftPct}%`,
                  width: `${widthPct}%`,
                  borderTopColor: isSel ? "var(--color-accent)" : "transparent",
                }}
                title={`${seg.segment_id} ${seg.matched_anchor_name} (${fmt(seg.start_sec)}–${fmt(seg.end_sec)})`}
              >
                <div
                  className="daw-seg-tint"
                  style={{ backgroundColor: shade, opacity: isSel ? 0.14 : 0.16 }}
                />
                <div className="daw-seg-header">
                  <span className="daw-seg-id mono">{seg.segment_id}</span>
                  <span className="daw-seg-label">{seg.matched_anchor_name}</span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Static Idle Waveform + GPU-Clipped Played Accent Overlay (0 React re-renders!) */}
        <StaticBarsSvg bars={bars} fill="var(--color-wave-idle)" opacity={0.68} />
        <div ref={playedClipRef} className="daw-wave-played-clip">
          <StaticBarsSvg bars={bars} fill="var(--color-accent)" opacity={0.92} />
        </div>

        {/* Free A-B Loop Region Overlay */}
        {loopA !== null && (
          <div
            className="ab-marker ab-marker-a mono"
            style={{ left: `${Math.max(0, Math.min(100, (loopA / safeDur) * 100))}%` }}
            title={`循环起点 A: ${fmt(loopA)}`}
          >
            A
          </div>
        )}
        {loopA !== null && loopB !== null && loopB > loopA && (
          <>
            <div
              className="ab-loop-region"
              style={{
                left: `${(loopA / safeDur) * 100}%`,
                width: `${((loopB - loopA) / safeDur) * 100}%`,
              }}
            />
            <div
              className="ab-marker ab-marker-b mono"
              style={{ left: `${Math.max(0, Math.min(100, (loopB / safeDur) * 100))}%` }}
              title={`循环终点 B: ${fmt(loopB)}`}
            >
              B
            </div>
          </>
        )}

        {/* GPU-Composited 60fps Live Playhead Needle */}
        <div ref={playheadRailRef} className="daw-playhead-rail">
          <div className="daw-playhead">
            <span className="daw-playhead-cap" />
          </div>
        </div>
      </div>

      {/* Quiet Monochrome Segment Selector Pills (only active uses --color-accent) */}
      <div className="segment-pills">
        {segments.map((seg, i) => (
          <button
            key={seg.segment_id}
            type="button"
            className={`segment-pill ${i === selectedSegIdx ? "is-selected" : ""}`}
            onClick={() => onSelectSegment(i, seg.start_sec + 0.05)}
          >
            <span className="mono seg-pill-id">{seg.segment_id}</span>
            <span className="seg-pill-title">{seg.matched_anchor_name}</span>
            <span className="mono seg-pill-time">
              {fmt(seg.start_sec)}–{fmt(seg.end_sec)}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
};
