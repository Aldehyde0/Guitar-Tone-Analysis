/**
 * Crisp zero-dependency Web Audio API woodblock metronome clicker.
 * Locked directly to song playback time & BPM so it stays phase-aligned
 * across 0.6x-1.0x speed changes, seeking, and A-B looping.
 */

let sharedCtx: AudioContext | null = null;

function getAudioCtx(): AudioContext | null {
  if (typeof window === "undefined") return null;
  if (!sharedCtx) {
    const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return null;
    sharedCtx = new Ctor();
  }
  if (sharedCtx.state === "suspended") {
    sharedCtx.resume().catch(() => {});
  }
  return sharedCtx;
}

export function playMetronomeClick(isDownbeat: boolean, volume = 0.45): void {
  const ctx = getAudioCtx();
  if (!ctx) return;

  const now = ctx.currentTime;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();

  // Crisp woodblock-style pitch: Beat 1 bright (1380Hz), Beats 2/3/4 warm (920Hz)
  const baseFreq = isDownbeat ? 1380 : 920;
  osc.type = "triangle";
  osc.frequency.setValueAtTime(baseFreq, now);
  osc.frequency.exponentialRampToValueAtTime(baseFreq * 0.65, now + 0.032);

  const amp = Math.max(0.02, Math.min(0.85, volume * (isDownbeat ? 1.0 : 0.68)));
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.linearRampToValueAtTime(amp, now + 0.0025);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.042);

  osc.connect(gain);
  gain.connect(ctx.destination);

  osc.start(now);
  osc.stop(now + 0.048);
}

/**
 * Helper hook-friendly controller that triggers crisp metronome clicks
 * whenever playback crosses a BPM beat boundary.
 */
export class BeatClickTracker {
  private lastBeatIdx = -1;

  reset(): void {
    this.lastBeatIdx = -1;
  }

  update(currentTimeSec: number, bpm: number, enabled: boolean, isPlaying: boolean, volume = 0.45): void {
    if (!enabled || !isPlaying || bpm <= 20) {
      this.lastBeatIdx = -1;
      return;
    }
    const beatDur = 60.0 / Math.max(40, Math.min(260, bpm));
    const idx = Math.floor(Math.max(0, currentTimeSec) / beatDur);
    if (this.lastBeatIdx < 0) {
      this.lastBeatIdx = idx;
      return;
    }
    if (idx !== this.lastBeatIdx) {
      // Avoid burst clicks when seeking far backward/forward; still click cleanly on normal forward beats
      const delta = idx - this.lastBeatIdx;
      this.lastBeatIdx = idx;
      if (delta === 1 || delta === 2) {
        playMetronomeClick(idx % 4 === 0, volume);
      }
    }
  }
}
