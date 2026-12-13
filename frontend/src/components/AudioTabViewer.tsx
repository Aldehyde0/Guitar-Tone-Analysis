import React, { useEffect, useMemo, useState } from "react";
import { FileMusic, RefreshCw, Sparkles } from "lucide-react";
import {
  downloadAudioTabGp5Blob,
  fetchCachedAudioTab,
  generateAudioTabApi,
} from "../api";
import type { AudioTabPreview } from "../types";

interface AudioTabViewerProps {
  resultId: string;
  songTitle: string;
  currentTime: number;
  onSeek: (sec: number) => void;
}

function fmtShort(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

export const AudioTabViewer: React.FC<AudioTabViewerProps> = ({
  resultId,
  songTitle,
  currentTime,
  onSeek,
}) => {
  const [preview, setPreview] = useState<AudioTabPreview | null>(null);
  const [loading, setLoading] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    setPreview(null);
    setErrorMsg(null);
    fetchCachedAudioTab(resultId)
      .then((res) => {
        if (res.available && res.preview) setPreview(res.preview);
      })
      .catch(() => {});
  }, [resultId]);

  const handleTranscribe = async (force = false) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await generateAudioTabApi(resultId, force);
      setPreview(res.preview);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "纯音频扒谱失败");
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadGp5 = async () => {
    setDownloading(true);
    setErrorMsg(null);
    try {
      const blob = await downloadAudioTabGp5Blob(resultId);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${songTitle.slice(0, 36)}_AudioTab.gp5`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1500);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "下载 GP5 失败");
    } finally {
      setDownloading(false);
    }
  };

  const activeSystemIdx = useMemo(() => {
    if (!preview || !preview.systems.length) return -1;
    const found = preview.systems.findIndex(
      (s) => currentTime >= s.start_sec && currentTime <= s.end_sec
    );
    if (found >= 0) return found;
    let best = 0;
    for (let i = 0; i < preview.systems.length; i++) {
      if (preview.systems[i].start_sec <= currentTime) best = i;
    }
    return best;
  }, [preview, currentTime]);

  return (
    <section className="tab-viewer-card audio-tab-card">
      <div className="tab-viewer-bar">
        <div className="tab-viewer-meta">
          <h3 className="section-heading">AI 纯音频自动扒谱（六线谱）</h3>
          {preview ? (
            <>
              <span className="neutral-badge mono">
                {preview.measures_count} 小节 · {preview.notes_transcribed} 音符
              </span>
              <span className="mono tab-time">
                {Math.round(preview.bpm)} BPM · 舒适把位(0-15品) {preview.fret_stats?.pct_within_0_15 ?? 98}%
              </span>
            </>
          ) : (
            <span className="rack-hint">
              无视频谱面的纯 MP3 曲目也可通过多音高识别 + Viterbi 6 弦指法优化自动生成参考六线谱与 .gp5
            </span>
          )}
        </div>
        <div className="tab-viewer-controls">
          <button
            type="button"
            className="btn-secondary compact"
            disabled={loading}
            onClick={() => handleTranscribe(Boolean(preview))}
          >
            {preview ? <RefreshCw size={13} /> : <Sparkles size={13} />}
            <span>{loading ? "音频扒谱中…" : preview ? "重新扒谱" : "一键 AI 音频扒谱"}</span>
          </button>
          {preview && (
            <button
              type="button"
              className="btn-primary compact"
              disabled={downloading}
              onClick={handleDownloadGp5}
            >
              <FileMusic size={14} />
              <span>{downloading ? "下载中…" : "导出音频扒谱 GP5"}</span>
            </button>
          )}
        </div>
      </div>

      {errorMsg && <div className="inline-error">{errorMsg}</div>}

      {preview && (
        <div className="audio-tab-systems">
          {preview.systems.map((sys, idx) => {
            const isActive = idx === activeSystemIdx;
            return (
              <div
                key={sys.system_index}
                className={`audio-tab-sys ${isActive ? "is-active" : ""}`}
                onClick={() => onSeek(sys.start_sec + 0.02)}
                title={`点击跳转至第 ${sys.bar_start}–${sys.bar_end} 小节 (${fmtShort(sys.start_sec)})`}
              >
                <div className="audio-tab-sys-head mono">
                  <span>
                    小节 {sys.bar_start}–{sys.bar_end} · {fmtShort(sys.start_sec)}–{fmtShort(sys.end_sec)}
                  </span>
                  {sys.marker && <span className="audio-tab-marker">{sys.marker}</span>}
                </div>
                <pre className="audio-tab-pre mono">{sys.ascii_tab}</pre>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
