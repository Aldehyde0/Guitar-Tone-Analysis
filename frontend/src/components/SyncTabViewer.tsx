import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Columns2,
  FileDown,
  FileMusic,
  LayoutGrid,
  Lock,
  Maximize2,
  Square as SingleIcon,
  Unlock,
  Video,
  VideoOff,
  X,
} from "lucide-react";
import {
  downloadGp5Blob,
  downloadTabPdfBlob,
  fetchJobStatus,
  startAsyncGp5Export,
} from "../api";
import type { SegmentAnalysis, TabPage } from "../types";

interface SyncTabViewerProps {
  resultId: string;
  songTitle: string;
  bpm: number;
  pages: TabPage[];
  segments?: SegmentAnalysis[];
  currentTime: number;
  isPlaying: boolean;
  playbackRate: number;
  sourceVideoUrl?: string | null;
  onSeek: (sec: number) => void;
}

type TabLayoutMode = "single" | "dual" | "grid";

function fmt(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

function fmtShort(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

export const SyncTabViewer: React.FC<SyncTabViewerProps> = ({
  resultId,
  songTitle,
  bpm,
  pages,
  segments = [],
  currentTime,
  isPlaying,
  playbackRate,
  sourceVideoUrl,
  onSeek,
}) => {
  const [followPlayback, setFollowPlayback] = useState(true);
  const [layoutMode, setLayoutMode] = useState<TabLayoutMode>("single");
  const [segmentFilter, setSegmentFilter] = useState<string>("all");
  const [pageJumpText, setPageJumpText] = useState("");
  const [dynamicCursor, setDynamicCursor] = useState(true);
  const [syncOffsetSec, setSyncOffsetSec] = useState(0);
  const [manualIdx, setManualIdx] = useState(0);
  const [zoomed, setZoomed] = useState(false);
  const [showVideo, setShowVideo] = useState(false);
  const [cleanPaper, setCleanPaper] = useState(true);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [exportingPdf, setExportingPdf] = useState(false);
  const [exportingGp5, setExportingGp5] = useState(false);
  const [gp5Progress, setGp5Progress] = useState<number>(0);
  const [exportMsg, setExportMsg] = useState<string | null>(null);
  const gp5PollRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (gp5PollRef.current !== null) {
        window.clearInterval(gp5PollRef.current);
        gp5PollRef.current = null;
      }
    };
  }, []);

  // Reset per-song filter when switching songs
  useEffect(() => {
    setSegmentFilter("all");
    setPageJumpText("");
    setManualIdx(0);
  }, [resultId]);

  // 60 fps interpolated smooth time for silky playhead gliding across the TAB staff
  const [smoothTime, setSmoothTime] = useState(currentTime);
  const anchorRef = useRef<{ audioTime: number; perfMs: number }>({
    audioTime: currentTime,
    perfMs: performance.now(),
  });
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    anchorRef.current = { audioTime: currentTime, perfMs: performance.now() };
    if (!isPlaying) {
      setSmoothTime(currentTime);
    }
  }, [currentTime, isPlaying]);

  useEffect(() => {
    if (!isPlaying || !dynamicCursor) {
      setSmoothTime(anchorRef.current.audioTime);
      return;
    }
    let rafId = 0;
    const tick = (now: number) => {
      const dt = Math.max(0, (now - anchorRef.current.perfMs) / 1000);
      setSmoothTime(anchorRef.current.audioTime + dt * playbackRate);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, dynamicCursor, playbackRate]);

  const effectiveTime = Math.max(0, smoothTime + syncOffsetSec);

  // Map every TAB page to its owning ToneCraft segment (by matched_tone_segment or midpoint timestamp)
  const pageSegMap = useMemo(() => {
    const out: Array<SegmentAnalysis | null> = [];
    for (const p of pages) {
      let found: SegmentAnalysis | null = null;
      if (p.matched_tone_segment) {
        found = segments.find((s) => s.segment_id === p.matched_tone_segment) ?? null;
      }
      if (!found && segments.length > 0) {
        const mid = 0.5 * (p.start_sec + p.end_sec);
        found =
          segments.find((s) => mid >= s.start_sec && mid <= s.end_sec) ??
          segments[0] ??
          null;
      }
      out.push(found);
    }
    return out;
  }, [pages, segments]);

  // Group pages by segment for quick section jump & filtering
  const segmentPageBuckets = useMemo(() => {
    return segments.map((seg) => {
      const indices: number[] = [];
      pageSegMap.forEach((mapped, idx) => {
        if (mapped?.segment_id === seg.segment_id) indices.push(idx);
      });
      return {
        segment: seg,
        pageIndices: indices,
      };
    }).filter((b) => b.pageIndices.length > 0);
  }, [segments, pageSegMap]);

  // Filtered page indices for the All-Sheets Gallery view
  const filteredGalleryIndices = useMemo(() => {
    const q = pageJumpText.trim().toLowerCase();
    const out: number[] = [];
    for (let i = 0; i < pages.length; i++) {
      const seg = pageSegMap[i];
      if (segmentFilter !== "all" && seg?.segment_id !== segmentFilter) continue;
      if (q) {
        const p = pages[i];
        const hay = `${p.page_id} ${i + 1} ${fmtShort(p.start_sec)} ${seg?.segment_id ?? ""} ${seg?.matched_anchor_name ?? ""}`.toLowerCase();
        if (!hay.includes(q)) continue;
      }
      out.push(i);
    }
    return out;
  }, [pages, pageSegMap, segmentFilter, pageJumpText]);

  const triggerBlobDownload = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  const handleExportPdf = async () => {
    setExportingPdf(true);
    setExportMsg(null);
    try {
      const blob = await downloadTabPdfBlob(resultId);
      triggerBlobDownload(blob, `${songTitle.slice(0, 36)}_ToneCraft.pdf`);
      setExportMsg("已生成去噪白底 A4 练习谱 PDF");
    } catch (err) {
      setExportMsg(err instanceof Error ? err.message : "PDF 导出失败");
    } finally {
      setExportingPdf(false);
    }
  };

  const handleExportGp5 = async () => {
    if (exportingGp5) return;
    setExportingGp5(true);
    setGp5Progress(5);
    setExportMsg(`正在后台启动本地 Qwen2.5-VL 识别全部 ${pages.length} 页六线谱并生成 .gp5…`);
    try {
      const { job_id } = await startAsyncGp5Export(resultId, null, false);
      if (gp5PollRef.current !== null) {
        window.clearInterval(gp5PollRef.current);
      }
      gp5PollRef.current = window.setInterval(async () => {
        try {
          const st = await fetchJobStatus(job_id);
          setGp5Progress(st.progress);
          setExportMsg(st.message);
          if (st.status === "done") {
            if (gp5PollRef.current !== null) {
              window.clearInterval(gp5PollRef.current);
              gp5PollRef.current = null;
            }
            const blob = await downloadGp5Blob(resultId);
            triggerBlobDownload(blob, `${songTitle.slice(0, 36)}_ToneCraft.gp5`);
            setExportingGp5(false);
          } else if (st.status === "error") {
            if (gp5PollRef.current !== null) {
              window.clearInterval(gp5PollRef.current);
              gp5PollRef.current = null;
            }
            setExportMsg(st.error || st.message || "GP5 导出失败");
            setExportingGp5(false);
          }
        } catch (pollErr) {
          if (gp5PollRef.current !== null) {
            window.clearInterval(gp5PollRef.current);
            gp5PollRef.current = null;
          }
          setExportMsg(pollErr instanceof Error ? pollErr.message : "查询 GP5 进度失败");
          setExportingGp5(false);
        }
      }, 900);
    } catch (err) {
      setExportMsg(err instanceof Error ? err.message : "GP5 导出失败");
      setExportingGp5(false);
    }
  };

  const syncedIdx = useMemo(() => {
    if (!pages.length) return 0;
    const found = pages.findIndex(
      (p) => effectiveTime >= p.start_sec && effectiveTime <= p.end_sec
    );
    if (found >= 0) return found;
    let best = 0;
    for (let i = 0; i < pages.length; i++) {
      if (pages[i].start_sec <= effectiveTime) best = i;
    }
    return best;
  }, [pages, effectiveTime]);

  const activeIdx = followPlayback ? syncedIdx : Math.min(manualIdx, pages.length - 1);
  const activePage = pages[activeIdx];
  const nextPage = activeIdx + 1 < pages.length ? pages[activeIdx + 1] : null;
  const activeSeg = pageSegMap[activeIdx];

  useEffect(() => {
    const v = videoRef.current;
    if (!showVideo || !v) return;
    v.playbackRate = playbackRate;
    if (Math.abs(v.currentTime - currentTime) > 0.35) {
      v.currentTime = currentTime;
    }
    if (isPlaying && v.paused) {
      v.play().catch(() => {});
    } else if (!isPlaying && !v.paused) {
      v.pause();
    }
  }, [showVideo, currentTime, isPlaying, playbackRate]);

  if (!activePage) return null;

  // Piecewise BPM + Barline-aligned playhead math
  const safeBpm = Math.max(40, Math.min(260, bpm || 120));
  const effBpm = Math.round(safeBpm * playbackRate);
  const barXs =
    activePage.bar_xs_norm && activePage.bar_xs_norm.length >= 2
      ? activePage.bar_xs_norm
      : [0.04, 0.98];
  const nBars = Math.max(1, barXs.length - 1);

  const pageDur = Math.max(0.4, activePage.end_sec - activePage.start_sec);
  const beatDurSec = 60.0 / safeBpm;
  const elapsedInPage = effectiveTime - activePage.start_sec;
  const isInsidePage =
    effectiveTime >= activePage.start_sec - 0.15 && effectiveTime <= activePage.end_sec + 0.15;

  const pageFrac = Math.max(0, Math.min(1, elapsedInPage / pageDur));
  const barFloat = Math.max(0, Math.min(nBars, pageFrac * nBars));
  const curBarIdx = Math.min(nBars - 1, Math.floor(barFloat));
  const curBarFrac = Math.max(0, Math.min(1, barFloat - curBarIdx));

  const barLeftNorm = barXs[curBarIdx] ?? 0.04;
  const barRightNorm = barXs[curBarIdx + 1] ?? 0.98;
  const cursorNorm = barLeftNorm + curBarFrac * (barRightNorm - barLeftNorm);
  const cursorPct = Math.max(0, Math.min(100, cursorNorm * 100));
  const activeBarLeftPct = barLeftNorm * 100;
  const activeBarWidthPct = Math.max(0, (barRightNorm - barLeftNorm) * 100);

  const globalBeatFloat = Math.max(0, effectiveTime / beatDurSec);
  const currentBeatNum = (Math.floor(globalBeatFloat) % 4) + 1;
  const beatFrac = globalBeatFloat - Math.floor(globalBeatFloat);
  const isDownbeatPulse = isPlaying && beatFrac < 0.28;

  const handleTabImageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!dynamicCursor) {
      setZoomed(true);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    const clickNorm = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));

    let targetBar = 0;
    let inBarFrac = 0;
    if (clickNorm <= barXs[0]) {
      targetBar = 0;
      inBarFrac = 0;
    } else if (clickNorm >= barXs[nBars]) {
      targetBar = nBars - 1;
      inBarFrac = 0.98;
    } else {
      for (let bi = 0; bi < nBars; bi++) {
        if (clickNorm >= barXs[bi] && clickNorm <= barXs[bi + 1]) {
          targetBar = bi;
          inBarFrac = (clickNorm - barXs[bi]) / Math.max(1e-4, barXs[bi + 1] - barXs[bi]);
          break;
        }
      }
    }
    const targetFrac = (targetBar + inBarFrac) / nBars;
    const targetSec = activePage.start_sec + targetFrac * pageDur - syncOffsetSec;
    onSeek(Math.max(0, targetSec));
  };

  const goTo = (idx: number, switchToSingle = false) => {
    const clamped = Math.max(0, Math.min(pages.length - 1, idx));
    setManualIdx(clamped);
    onSeek(pages[clamped].start_sec + 0.05);
    if (switchToSingle && layoutMode === "grid") {
      setLayoutMode("single");
    }
  };

  // Compact ±2 page window around active page
  const startWin = Math.max(0, Math.min(activeIdx - 2, pages.length - 5));
  const endWin = Math.min(pages.length - 1, startWin + 4);
  const nearbyIndices: number[] = [];
  for (let i = startWin; i <= endWin; i++) nearbyIndices.push(i);

  const progressPct = pages.length > 1 ? (activeIdx / (pages.length - 1)) * 100 : 100;
  const hoverPage = hoverIdx !== null ? pages[hoverIdx] : null;
  const hoverPct = hoverIdx !== null ? (hoverIdx / Math.max(pages.length - 1, 1)) * 100 : 0;

  const renderPlayheadOverlay = () => {
    if (!dynamicCursor || !isInsidePage) return null;
    return (
      <>
        <div
          className="tab-active-bar-hl"
          style={{
            left: `${activeBarLeftPct}%`,
            width: `${activeBarWidthPct}%`,
          }}
        />
        <div
          className={`tab-playhead-cursor ${isDownbeatPulse ? "is-pulse" : ""}`}
          style={{ left: `${cursorPct}%` }}
        >
          <span className="tab-playhead-flag mono">
            B{curBarIdx + 1}·{currentBeatNum}/4
          </span>
        </div>
      </>
    );
  };

  return (
    <section className="tab-viewer-card">
      <div className="tab-viewer-bar">
        <div className="tab-viewer-meta">
          <h3 className="section-heading">同步六线谱</h3>
          <span className="neutral-badge mono">
            {activePage.page_id} / {pages.length}
          </span>
          <span className="mono tab-time">
            {fmt(activePage.start_sec)} – {fmt(activePage.end_sec)}
          </span>
          {activeSeg && (
            <span className="tab-seg-tag" title={activeSeg.matched_anchor_name}>
              {activeSeg.segment_id} · {activeSeg.matched_anchor_name.slice(0, 12)}
            </span>
          )}
          {dynamicCursor && (
            <span
              className={`tab-bpm-pill mono ${isDownbeatPulse ? "is-beat" : ""}`}
              title="按歌曲 BPM 与每页小节线实时推进进度线"
            >
              <span className="tab-beat-dot" />
              {effBpm} BPM · {currentBeatNum}/4
            </span>
          )}
        </div>

        <div className="tab-viewer-controls">
          {/* Multi-Sheet Layout Mode Switcher (Single / Dual Next-Page / All-Pages Gallery) */}
          {pages.length > 1 && (
            <div className="tab-mode-segmented" role="group" aria-label="多谱面显示模式切换">
              <button
                type="button"
                className={`tab-mode-btn ${layoutMode === "single" ? "is-active" : ""}`}
                onClick={() => setLayoutMode("single")}
                title="单页大图跟弹模式"
              >
                <SingleIcon size={12} />
                <span>单页</span>
              </button>
              <button
                type="button"
                className={`tab-mode-btn ${layoutMode === "dual" ? "is-active" : ""}`}
                onClick={() => setLayoutMode("dual")}
                title="双页连续模式（当前页 + 下一页提前预看，翻页不手忙脚乱）"
              >
                <Columns2 size={12} />
                <span>双页预看</span>
              </button>
              <button
                type="button"
                className={`tab-mode-btn ${layoutMode === "grid" ? "is-active" : ""}`}
                onClick={() => setLayoutMode("grid")}
                title={`全部 ${pages.length} 张谱面总览与按段落筛选切换`}
              >
                <LayoutGrid size={12} />
                <span>全部谱面 ({pages.length})</span>
              </button>
            </div>
          )}

          <button
            type="button"
            className={`btn-ghost compact ${dynamicCursor ? "is-active" : ""}`}
            onClick={() => setDynamicCursor((v) => !v)}
            title="开启后按歌曲 BPM 与小节线在谱面上实时显示动态进度线"
          >
            <Activity size={14} />
            <span>{dynamicCursor ? "动态进度线" : "静态谱面"}</span>
          </button>

          {dynamicCursor && (
            <div className="tab-offset-group mono" title="微调进度线与音频的同步偏移">
              <button
                type="button"
                className="tab-offset-btn"
                onClick={() => setSyncOffsetSec((v) => Number((v - 0.1).toFixed(1)))}
              >
                -0.1s
              </button>
              <button
                type="button"
                className="tab-offset-val"
                onClick={() => setSyncOffsetSec(0)}
                title="点击归零偏移"
              >
                {syncOffsetSec >= 0 ? `+${syncOffsetSec.toFixed(1)}` : syncOffsetSec.toFixed(1)}s
              </button>
              <button
                type="button"
                className="tab-offset-btn"
                onClick={() => setSyncOffsetSec((v) => Number((v + 0.1).toFixed(1)))}
              >
                +0.1s
              </button>
            </div>
          )}

          <button
            type="button"
            className="btn-ghost compact"
            disabled={exportingPdf}
            onClick={handleExportPdf}
            title="导出去游标白底 A4 练习谱 PDF（含音色切换批注）"
          >
            <FileDown size={14} />
            <span>{exportingPdf ? "生成 PDF…" : "导出 PDF"}</span>
          </button>
          <button
            type="button"
            className="btn-ghost compact"
            disabled={exportingGp5}
            onClick={handleExportGp5}
            title={`调用本地开源视觉模型 Qwen2.5-VL-3B 后台异步识别全部 ${pages.length} 页并导出完整 Guitar Pro (.gp5)`}
          >
            <FileMusic size={14} />
            <span>{exportingGp5 ? `导出中 ${gp5Progress}%` : `导出全曲 GP5`}</span>
          </button>
          <button
            type="button"
            className={`btn-ghost compact ${cleanPaper ? "is-active" : ""}`}
            onClick={() => setCleanPaper((v) => !v)}
            title="去色降噪滤除视频底色，保持纯净黑白谱面"
          >
            <span>{cleanPaper ? "黑白谱" : "原视频色"}</span>
          </button>
          {sourceVideoUrl && (
            <button
              type="button"
              className={`btn-ghost compact ${showVideo ? "is-active" : ""}`}
              onClick={() => setShowVideo((v) => !v)}
            >
              {showVideo ? <VideoOff size={14} /> : <Video size={14} />}
              <span>{showVideo ? "关视频" : "手型"}</span>
            </button>
          )}
          <button
            type="button"
            className={`btn-ghost compact ${followPlayback ? "is-active" : ""}`}
            onClick={() => {
              setManualIdx(activeIdx);
              setFollowPlayback((v) => !v);
            }}
          >
            {followPlayback ? <Lock size={14} /> : <Unlock size={14} />}
            <span>{followPlayback ? "自动" : "手动"}</span>
          </button>
          <button
            type="button"
            className="btn-ghost compact"
            disabled={activeIdx <= 0}
            onClick={() => goTo(activeIdx - 1)}
            aria-label="上一页谱面"
          >
            <ChevronLeft size={15} />
          </button>
          <button
            type="button"
            className="btn-ghost compact"
            disabled={activeIdx >= pages.length - 1}
            onClick={() => goTo(activeIdx + 1)}
            aria-label="下一页谱面"
          >
            <ChevronRight size={15} />
          </button>
          <button
            type="button"
            className="btn-ghost compact"
            onClick={() => setZoomed(true)}
            aria-label="放大查看谱面"
          >
            <Maximize2 size={14} />
          </button>
        </div>
      </div>

      {/* Quick Section / Multi-Sheet Jump Strip (always handy for multi-page songs!) */}
      {pages.length > 1 && segmentPageBuckets.length > 1 && (
        <div className="tab-section-jump-bar" role="group" aria-label="按音乐段落快速定位对应谱面">
          <span className="clip-bar-label">
            {layoutMode === "grid" ? "按段落筛选谱面" : "按段落跳谱"}
          </span>
          <div className="tab-sec-chips">
            {layoutMode === "grid" && (
              <button
                type="button"
                className={`clip-pill ${segmentFilter === "all" ? "is-active" : ""}`}
                onClick={() => setSegmentFilter("all")}
              >
                全部 ({pages.length}页)
              </button>
            )}
            {segmentPageBuckets.map(({ segment, pageIndices }) => {
              const firstIdx = pageIndices[0];
              const lastIdx = pageIndices[pageIndices.length - 1];
              const isCurrentSeg =
                layoutMode === "grid"
                  ? segmentFilter === segment.segment_id
                  : activeSeg?.segment_id === segment.segment_id;
              return (
                <button
                  key={segment.segment_id}
                  type="button"
                  className={`clip-pill ${isCurrentSeg ? "is-active" : ""}`}
                  onClick={() => {
                    if (layoutMode === "grid") {
                      setSegmentFilter(segment.segment_id);
                    } else {
                      goTo(firstIdx);
                    }
                  }}
                  title={`${segment.segment_id} · ${segment.matched_anchor_name}（${pages[firstIdx].page_id}–${pages[lastIdx].page_id}，共 ${pageIndices.length} 页）`}
                >
                  <span className="mono">{segment.segment_id}</span>{" "}
                  {segment.matched_anchor_name.slice(0, 8)} ·{" "}
                  <span className="mono">
                    {pages[firstIdx].page_id}
                    {pageIndices.length > 1 ? `-${pages[lastIdx].page_id}` : ""}
                  </span>
                </button>
              );
            })}
          </div>
          {layoutMode === "grid" && (
            <input
              type="text"
              className="tab-grid-filter-input mono"
              value={pageJumpText}
              onChange={(e) => setPageJumpText(e.target.value)}
              placeholder="搜页码/时间 (如 P12 / 01:20)"
              aria-label="筛选谱面页码或时间"
            />
          )}
        </div>
      )}

      {exportMsg && (
        <div className="tab-export-status">
          <div className="tab-export-status-row">
            <span>{exportMsg}</span>
            {exportingGp5 && <span className="mono">{gp5Progress}%</span>}
          </div>
          {exportingGp5 && (
            <div className="tab-export-bar">
              <div className="tab-export-bar-fill" style={{ width: `${gp5Progress}%` }} />
            </div>
          )}
        </div>
      )}

      {/* VIEW 1: ALL-PAGES MULTI-SHEET GALLERY (find & switch between all sheets visually!) */}
      {layoutMode === "grid" ? (
        <div className="tab-gallery-grid">
          {filteredGalleryIndices.map((idx) => {
            const p = pages[idx];
            const seg = pageSegMap[idx];
            const isCurrent = idx === activeIdx;
            return (
              <button
                key={p.page_id}
                type="button"
                className={`tab-gallery-card ${isCurrent ? "is-current" : ""}`}
                onClick={() => goTo(idx, true)}
                title={`点击跳转至 ${p.page_id}（${fmtShort(p.start_sec)}–${fmtShort(p.end_sec)}）并进入大图跟弹`}
              >
                <div className="tab-gallery-head">
                  <span className="tab-gallery-pid mono">{p.page_id}</span>
                  <span className="tab-gallery-time mono">
                    {fmtShort(p.start_sec)}–{fmtShort(p.end_sec)}
                  </span>
                  {seg && (
                    <span className="tab-gallery-seg">{seg.segment_id}</span>
                  )}
                  {isCurrent && <span className="tab-gallery-now">当前</span>}
                </div>
                <div className="tab-gallery-thumb">
                  <img
                    src={p.image_url}
                    alt={`六线谱 ${p.page_id}`}
                    loading="lazy"
                    className={cleanPaper ? "tab-img-clean" : ""}
                  />
                </div>
              </button>
            );
          })}
          {filteredGalleryIndices.length === 0 && (
            <div className="empty-inline">当前筛选条件下暂无匹配谱面，点击「全部」或清空关键词查看。</div>
          )}
        </div>
      ) : (
        /* VIEW 2 & 3: SINGLE-PAGE OR DUAL-PAGE (CURRENT + NEXT PREVIEW) */
        <div className={`tab-stage-grid ${showVideo && sourceVideoUrl ? "with-video" : ""}`}>
          {showVideo && sourceVideoUrl && (
            <div className="sync-video-box">
              <video ref={videoRef} src={sourceVideoUrl} muted playsInline />
            </div>
          )}
          <div className="tab-sheets-stack">
            <div
              className={`tab-image-frame ${dynamicCursor ? "has-dynamic-cursor" : ""}`}
              onClick={handleTabImageClick}
              onDoubleClick={() => setZoomed(true)}
              title={
                dynamicCursor
                  ? "点击谱面任意小节直接跳转播放 · 双击放大"
                  : "点击放大高清六线谱"
              }
            >
              <div className="tab-img-stage">
                <img
                  src={activePage.image_url}
                  alt={`六线谱 ${activePage.page_id}`}
                  className={cleanPaper ? "tab-img-clean" : ""}
                />
                {renderPlayheadOverlay()}
              </div>
            </div>

            {layoutMode === "dual" && nextPage && (
              <div
                className="tab-next-preview-frame"
                onClick={() => goTo(activeIdx + 1)}
                title={`下一页预看：点击立即切到 ${nextPage.page_id}`}
              >
                <div className="tab-next-banner">
                  <span className="mono">下一页预看 · {nextPage.page_id}</span>
                  <span className="mono">
                    {fmtShort(nextPage.start_sec)} – {fmtShort(nextPage.end_sec)}
                  </span>
                </div>
                <div className="tab-img-stage">
                  <img
                    src={nextPage.image_url}
                    alt={`下一页预看 ${nextPage.page_id}`}
                    className={cleanPaper ? "tab-img-clean" : ""}
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Slim Scrubbable Page Progress Bar + Live Hover Sheet Thumbnail Preview + Compact ±2 Page Window */}
      <div className="tab-scrubber-row">
        <div
          className="tab-progress-bar"
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(
              0,
              Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1))
            );
            setHoverIdx(Math.round(ratio * (pages.length - 1)));
          }}
          onMouseLeave={() => setHoverIdx(null)}
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(
              0,
              Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1))
            );
            goTo(Math.round(ratio * (pages.length - 1)));
          }}
          title="悬停实时预览各页谱面，点击直接跳页"
        >
          <div className="tab-progress-fill" style={{ width: `${progressPct}%` }} />
          {hoverPage && hoverIdx !== null && (
            <div
              className="tab-hover-preview-pop"
              style={{ left: `${Math.max(12, Math.min(88, hoverPct))}%` }}
            >
              <div className="tab-hover-preview-meta mono">
                <span>{hoverPage.page_id}</span>
                <span>{fmtShort(hoverPage.start_sec)}</span>
                {pageSegMap[hoverIdx] && <span>{pageSegMap[hoverIdx]?.segment_id}</span>}
              </div>
              <img
                src={hoverPage.image_url}
                alt={`预览 ${hoverPage.page_id}`}
                className={cleanPaper ? "tab-img-clean" : ""}
              />
            </div>
          )}
        </div>

        <div className="tab-nearby-pills">
          {nearbyIndices.map((idx) => (
            <button
              key={pages[idx].page_id}
              type="button"
              className={`tab-dot mono ${idx === activeIdx ? "is-current" : ""}`}
              onClick={() => goTo(idx)}
            >
              {pages[idx].page_id}
            </button>
          ))}
        </div>
      </div>

      {zoomed && (
        <div className="modal-backdrop" onClick={() => setZoomed(false)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-bar">
              <span className="mono">
                {activePage.page_id} / {pages.length} [{fmt(activePage.start_sec)} –{" "}
                {fmt(activePage.end_sec)}] · {effBpm} BPM
              </span>
              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <button
                  type="button"
                  className="btn-ghost compact"
                  disabled={activeIdx <= 0}
                  onClick={() => goTo(activeIdx - 1)}
                >
                  <ChevronLeft size={15} />
                  <span>上一页</span>
                </button>
                <button
                  type="button"
                  className="btn-ghost compact"
                  disabled={activeIdx >= pages.length - 1}
                  onClick={() => goTo(activeIdx + 1)}
                >
                  <span>下一页</span>
                  <ChevronRight size={15} />
                </button>
                <button type="button" className="btn-ghost compact" onClick={() => setZoomed(false)}>
                  <X size={16} />
                </button>
              </div>
            </div>
            <div className="tab-img-stage modal-stage" onClick={handleTabImageClick}>
              <img
                src={activePage.image_url}
                alt={activePage.page_id}
                className={`modal-img ${cleanPaper ? "tab-img-clean" : ""}`}
              />
              {renderPlayheadOverlay()}
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
