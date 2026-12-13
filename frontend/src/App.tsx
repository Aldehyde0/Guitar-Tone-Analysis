import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AudioWaveform,
  FolderSearch,
  Guitar,
  Heart,
  Layers,
  Maximize2,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Play,
  RefreshCw,
  Repeat,
  Search,
  Sliders,
  UploadCloud,
  Volume2,
  X,
} from "lucide-react";
import {
  analyzeLocalFile,
  fetchHealth,
  fetchJobStatus,
  fetchLibrary,
  fetchResult,
  reseparateResult,
  retranslateGear,
  toggleFavoriteApi,
  uploadAndAnalyze,
} from "./api";
import { AudioTabViewer } from "./components/AudioTabViewer";
import { InlineEQChart } from "./components/InlineEQChart";
import { MultiTrackMixer } from "./components/MultiTrackMixer";
import { PedalboardRack } from "./components/PedalboardRack";
import { SyncTabViewer } from "./components/SyncTabViewer";
import { WaveformTimeline } from "./components/WaveformTimeline";
import { BeatClickTracker } from "./utils/metronome";
import type {
  AnalyzedLibraryItem,
  GearProfile,
  GearType,
  HealthInfo,
  JobStatus,
  LibraryResponse,
  PickupConfig,
  ResultPayload,
  SeparationMode,
} from "./types";

const SEPARATION_MODE_LABELS: Record<SeparationMode, string> = {
  roformer_cascade: "高精级联 (去人声→BS-RoFormer-SW)",
  bs_roformer_sw: "高精单阶段 (BS-RoFormer-SW)",
  htdemucs_6s: "极速模式 (Demucs 6轨)",
};

const SEPARATION_SHORT_BADGE: Record<SeparationMode, string> = {
  roformer_cascade: "BS-RoFormer 级联",
  bs_roformer_sw: "BS-RoFormer-SW",
  htdemucs_6s: "Demucs 6轨",
};

const SEG_SHADES = [
  "var(--seg-0)",
  "var(--seg-1)",
  "var(--seg-2)",
  "var(--seg-3)",
  "var(--seg-4)",
  "var(--seg-5)",
];

const LOCAL_FAV_KEY = "tonecraft_favorites_v1";

function fmtTime(sec: number): string {
  const safe = Math.max(0, sec);
  const m = Math.floor(safe / 60);
  const s = (safe % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

function readLocalFavs(): string[] {
  try {
    const raw = window.localStorage.getItem(LOCAL_FAV_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x) => typeof x === "string") : [];
  } catch {
    return [];
  }
}

function writeLocalFavs(ids: string[]): void {
  try {
    window.localStorage.setItem(LOCAL_FAV_KEY, JSON.stringify(ids));
  } catch {
    // Ignore storage quota errors
  }
}

type TrackMode = "original" | "guitar" | "backing";
type NavTab = "workbench" | "library" | "favorites" | "import" | "gear";

export function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [library, setLibrary] = useState<LibraryResponse>({
    styles: [],
    analyzed: [],
    local_files: [],
  });

  // Left-rail navigation + collapsible drawer state
  const [activeNav, setActiveNav] = useState<NavTab>("workbench");
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [styleFilter, setStyleFilter] = useState<string>("all");
  const [onlyWithTabs, setOnlyWithTabs] = useState(true);
  const [drawerFavOnly, setDrawerFavOnly] = useState(false);
  const [favoriteIds, setFavoriteIds] = useState<Set<string>>(() => new Set(readLocalFavs()));

  const [gear, setGear] = useState<GearProfile>({
    guitar_pickup_config: "HSS",
    gear_type: "entry_multi_fx",
    gear_model_hint: "NUX MG-300",
  });
  const [extractTabs, setExtractTabs] = useState(true);
  const [separationMode, setSeparationMode] = useState<SeparationMode>("roformer_cascade");
  const [dragging, setDragging] = useState(false);

  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [result, setResult] = useState<ResultPayload | null>(null);
  const [selectedSegIdx, setSelectedSegIdx] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [trackMode, setTrackMode] = useState<TrackMode>("guitar");
  const [workbenchView, setWorkbenchView] = useState<"tone" | "stems">("stems");
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [loopSegment, setLoopSegment] = useState(false);
  const [metronomeOn, setMetronomeOn] = useState(false);
  const [loopA, setLoopA] = useState<number | null>(null);
  const [loopB, setLoopB] = useState<number | null>(null);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [zoomPlot, setZoomPlot] = useState(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const beatTrackerRef = useRef<BeatClickTracker>(new BeatClickTracker());
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => {});
    refreshLibrary(true);
  }, []);

  const refreshLibrary = async (autoOpenFirst = false) => {
    try {
      const lib = await fetchLibrary();
      setLibrary(lib);
      // Merge backend persistent favorites with any local ones
      const serverFavs = lib.analyzed.filter((x) => x.is_favorite).map((x) => x.result_id);
      if (serverFavs.length > 0) {
        const merged = Array.from(new Set([...serverFavs]));
        setFavoriteIds(new Set(merged));
        writeLocalFavs(merged);
      }
      if (autoOpenFirst && lib.analyzed.length > 0 && !result) {
        const firstTabSong = lib.analyzed.find((x) => x.tab_page_count > 0) || lib.analyzed[0];
        await openResult(firstTabSong.result_id);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "无法连接到本地 Python 后端 (127.0.0.1:8765)");
    }
  };

  const openResult = async (resultId: string, switchToWorkbench = true) => {
    setErrorMsg(null);
    try {
      const data = await fetchResult(resultId);
      setResult(data);
      setSelectedSegIdx(0);
      setCurrentTime(0);
      setIsPlaying(false);
      if (switchToWorkbench) {
        setActiveNav("workbench");
      }
      if (data.analysis.gear_profile) {
        setGear(data.analysis.gear_profile);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "加载结果失败");
    }
  };

  const handleToggleFavorite = async (resultId: string, e?: React.MouseEvent) => {
    if (e) e.stopPropagation();
    // Optimistic toggle
    setFavoriteIds((prev) => {
      const next = new Set(prev);
      if (next.has(resultId)) {
        next.delete(resultId);
      } else {
        next.add(resultId);
      }
      writeLocalFavs(Array.from(next));
      return next;
    });
    try {
      const res = await toggleFavoriteApi(resultId);
      const synced = new Set(res.favorites);
      setFavoriteIds(synced);
      writeLocalFavs(res.favorites);
      setLibrary((prev) => ({
        ...prev,
        analyzed: prev.analyzed.map((item) => ({
          ...item,
          is_favorite: synced.has(item.result_id),
        })),
      }));
    } catch {
      // Keep local favorite state if offline
    }
  };

  const matchesSearch = (item: AnalyzedLibraryItem, rawQuery: string): boolean => {
    const tokens = rawQuery
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean);
    if (tokens.length === 0) return true;
    const blob = [
      item.title,
      item.artist_name || "",
      item.search_aliases || "",
      item.style_name,
      item.primary_tone,
    ]
      .join(" ")
      .toLowerCase();
    return tokens.every((tok) => blob.includes(tok));
  };

  const filteredSongs = useMemo(() => {
    const favOnly = activeNav === "favorites" || (activeNav === "workbench" && drawerFavOnly);
    return library.analyzed
      .filter((item) => {
        if (favOnly && !favoriteIds.has(item.result_id)) return false;
        if (onlyWithTabs && !favOnly && item.tab_page_count <= 0) return false;
        if (styleFilter !== "all" && item.style_id !== styleFilter) return false;
        if (!matchesSearch(item, searchQuery)) return false;
        return true;
      })
      .sort((a, b) => {
        const fa = favoriteIds.has(a.result_id) ? 0 : 1;
        const fb = favoriteIds.has(b.result_id) ? 0 : 1;
        if (fa !== fb) return fa - fb;
        return 0;
      });
  }, [library.analyzed, activeNav, drawerFavOnly, favoriteIds, onlyWithTabs, styleFilter, searchQuery]);

  const tabSongsCount = useMemo(
    () => library.analyzed.filter((x) => x.tab_page_count > 0).length,
    [library.analyzed]
  );

  const favCount = useMemo(
    () => library.analyzed.filter((x) => favoriteIds.has(x.result_id)).length,
    [library.analyzed, favoriteIds]
  );

  const activeSongMeta = useMemo(
    () => library.analyzed.find((x) => x.result_id === result?.result_id) || null,
    [library.analyzed, result]
  );

  useEffect(() => {
    if (!activeJob || activeJob.status === "done" || activeJob.status === "error") return;
    const timer = window.setInterval(async () => {
      try {
        const st = await fetchJobStatus(activeJob.job_id);
        setActiveJob(st);
        if (st.status === "done" && st.result_id) {
          window.clearInterval(timer);
          await refreshLibrary(false);
          await openResult(st.result_id, true);
        } else if (st.status === "error") {
          window.clearInterval(timer);
          setErrorMsg(st.error || st.message);
        }
      } catch {
        // Keep polling
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [activeJob]);

  const activeAudioUrl = useMemo(() => {
    if (!result) return "";
    if (trackMode === "original") return result.media.original_audio_url;
    if (trackMode === "backing") return result.media.backing_audio_url;
    return result.media.guitar_audio_url;
  }, [result, trackMode]);

  const segments = result?.analysis.segments ?? [];
  const selectedSeg = segments[Math.min(selectedSegIdx, Math.max(0, segments.length - 1))] || null;

  const switchTrack = (nextMode: TrackMode) => {
    if (nextMode === trackMode) return;
    const el = audioRef.current;
    const savedTime = el ? el.currentTime : currentTime;
    const wasPlaying = isPlaying;
    setTrackMode(nextMode);
    window.setTimeout(() => {
      const a = audioRef.current;
      if (!a) return;
      const restore = () => {
        a.currentTime = savedTime;
        a.playbackRate = playbackRate;
        if (wasPlaying) a.play().catch(() => {});
        a.removeEventListener("loadedmetadata", restore);
      };
      a.addEventListener("loadedmetadata", restore);
      a.load();
    }, 0);
  };

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  // Reset A-B loop & metronome tracker when switching songs
  useEffect(() => {
    setLoopA(null);
    setLoopB(null);
    beatTrackerRef.current.reset();
  }, [result?.result_id]);

  // 60 fps rAF guard for accurate single-track A-B looping & phase-locked Web Audio metronome clicks
  useEffect(() => {
    if (!isPlaying || workbenchView !== "tone" || !result) {
      beatTrackerRef.current.reset();
      return;
    }
    let rafId = 0;
    const tick = () => {
      const a = audioRef.current;
      if (a && !a.paused) {
        const t = a.currentTime;
        if (loopA !== null && loopB !== null && loopB > loopA + 0.3 && t >= loopB) {
          a.currentTime = loopA;
          beatTrackerRef.current.reset();
        }
        beatTrackerRef.current.update(t, result.analysis.bpm, metronomeOn, true, 0.42);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, workbenchView, result, loopA, loopB, metronomeOn]);

  const seekTo = (sec: number) => {
    const a = audioRef.current;
    const clamped = Math.max(0, Math.min(result?.analysis.duration_sec ?? 0, sec));
    setCurrentTime(clamped);
    if (a) {
      a.currentTime = clamped;
    }
  };

  const togglePlay = () => {
    const a = audioRef.current;
    if (!a) return;
    if (isPlaying) {
      a.pause();
      setIsPlaying(false);
    } else {
      a.playbackRate = playbackRate;
      a.play().then(() => setIsPlaying(true)).catch(() => {});
    }
  };

  const keyHandlerRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyHandlerRef.current = (e: KeyboardEvent) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (e.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA") {
      e.preventDefault();
      setDrawerOpen(true);
      searchInputRef.current?.focus();
      return;
    }
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (!result) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePlay();
    } else if (e.key === "1") {
      switchTrack("original");
    } else if (e.key === "2") {
      switchTrack("guitar");
    } else if (e.key === "3") {
      switchTrack("backing");
    } else if (e.key.toLowerCase() === "l") {
      setLoopSegment((v) => !v);
    } else if (e.key === "ArrowLeft") {
      seekTo(currentTime - 5);
    } else if (e.key === "ArrowRight") {
      seekTo(currentTime + 5);
    }
  };

  useEffect(() => {
    const listener = (e: KeyboardEvent) => keyHandlerRef.current(e);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  const handleTimeUpdate = () => {
    const a = audioRef.current;
    if (!a || !result) return;
    const t = a.currentTime;
    setCurrentTime(t);

    if (loopSegment && selectedSeg && t >= selectedSeg.end_sec) {
      a.currentTime = selectedSeg.start_sec;
      return;
    }
    const idx = result.analysis.segments.findIndex((s) => t >= s.start_sec && t <= s.end_sec);
    if (idx >= 0 && idx !== selectedSegIdx && !loopSegment) {
      setSelectedSegIdx(idx);
    }
  };

  const handleGearChange = async (next: GearProfile) => {
    setGear(next);
    if (result) {
      try {
        const updated = await retranslateGear(result.result_id, next);
        setResult(updated);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "更新设备翻译失败");
      }
    }
  };

  const startUploadFile = async (file: File) => {
    setErrorMsg(null);
    try {
      const { job_id } = await uploadAndAnalyze(file, gear, extractTabs, separationMode);
      setActiveJob({
        job_id,
        status: "queued",
        progress: 5,
        message: `已上传 ${file.name}，正在进入 ${SEPARATION_SHORT_BADGE[separationMode]} 分离流水线...`,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "上传失败");
    }
  };

  const startLocalFile = async (path: string, name: string) => {
    setErrorMsg(null);
    try {
      const { job_id } = await analyzeLocalFile(path, gear, extractTabs, separationMode);
      setActiveJob({
        job_id,
        status: "queued",
        progress: 5,
        message: `已提交本地文件 ${name}，正在使用 ${SEPARATION_SHORT_BADGE[separationMode]} 解析...`,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "提交失败");
    }
  };

  const handleReseparateCurrent = async () => {
    if (!result) return;
    setErrorMsg(null);
    if (audioRef.current) {
      audioRef.current.pause();
    }
    setIsPlaying(false);
    try {
      const { job_id } = await reseparateResult(result.result_id, separationMode);
      setActiveJob({
        job_id,
        status: "queued",
        progress: 5,
        message: `正在用 ${SEPARATION_MODE_LABELS[separationMode]} 重新分离《${result.title}》...`,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "重新分离提交失败");
    }
  };

  const handleNavClick = (tab: NavTab) => {
    if (tab === "gear") {
      setActiveNav("gear");
      setDrawerOpen(true);
      return;
    }
    if (tab === "favorites") {
      setDrawerFavOnly(true);
      setActiveNav("favorites");
      setDrawerOpen(true);
      return;
    }
    if (tab === "library") {
      setDrawerFavOnly(false);
      setActiveNav("library");
      setDrawerOpen(true);
      return;
    }
    setActiveNav(tab);
  };

  const isCurrentFav = result ? favoriteIds.has(result.result_id) : false;

  return (
    <div className="daw-shell">
      {/* Zone 1: Slim Pro-DAW Left Icon Rail */}
      <aside className="icon-rail" aria-label="主导航侧栏">
        <button
          type="button"
          className="rail-brand"
          onClick={() => handleNavClick("workbench")}
          title="ToneCraft 电吉他音色工作台"
        >
          <Guitar size={19} />
        </button>

        <nav className="rail-nav">
          <button
            type="button"
            className={`rail-btn ${activeNav === "workbench" ? "is-active" : ""}`}
            onClick={() => handleNavClick("workbench")}
            title="音色工作台"
            aria-label="音色工作台"
          >
            <AudioWaveform size={18} />
            <span className="rail-label">工作台</span>
          </button>

          <button
            type="button"
            className={`rail-btn ${activeNav === "library" ? "is-active" : ""}`}
            onClick={() => handleNavClick("library")}
            title={`曲库与搜索 (${tabSongsCount} 首带谱)`}
            aria-label="曲库与搜索"
          >
            <FolderSearch size={18} />
            <span className="rail-label">曲库</span>
          </button>

          <button
            type="button"
            className={`rail-btn ${activeNav === "favorites" ? "is-active" : ""}`}
            onClick={() => handleNavClick("favorites")}
            title={`我的收藏夹 (${favCount})`}
            aria-label="我的收藏夹"
          >
            <span className="rail-icon-wrap">
              <Heart size={18} />
              {favCount > 0 && <span className="rail-badge mono">{favCount}</span>}
            </span>
            <span className="rail-label">收藏</span>
          </button>

          <button
            type="button"
            className={`rail-btn ${activeNav === "import" ? "is-active" : ""}`}
            onClick={() => handleNavClick("import")}
            title="导入本地 MP3 / MP4"
            aria-label="导入解析"
          >
            <UploadCloud size={18} />
            <span className="rail-label">导入</span>
          </button>

          <button
            type="button"
            className={`rail-btn ${activeNav === "gear" ? "is-active" : ""}`}
            onClick={() => handleNavClick("gear")}
            title="我的吉他与效果器设备"
            aria-label="我的设备"
          >
            <Sliders size={18} />
            <span className="rail-label">设备</span>
          </button>
        </nav>

        <div className="rail-bottom">
          <button
            type="button"
            className="rail-btn compact"
            onClick={() => setDrawerOpen((v) => !v)}
            title={drawerOpen ? "收起侧栏面板" : "展开侧栏面板"}
            aria-label={drawerOpen ? "收起侧栏" : "展开侧栏"}
          >
            {drawerOpen ? <PanelLeftClose size={17} /> : <PanelLeftOpen size={17} />}
          </button>
          {health && (
            <div
              className="rail-status"
              title={`${health.gpu_name || "CPU"} · ToneRouter v2.1${
                health.learned_model_metrics
                  ? ` · OOF ${(health.learned_model_metrics.window_oof_top1_acc * 100).toFixed(0)}%`
                  : ""
              }`}
            >
              <span className={`led ${health.cuda_available ? "led-on" : "led-off"}`} />
              <span className="rail-status-txt mono">{health.cuda_available ? "GPU" : "CPU"}</span>
            </div>
          )}
        </div>
      </aside>

      {/* Zone 2: Collapsible Context Drawer (Search + Favorites + Track List / Gear Config) */}
      {drawerOpen && (
        <aside className="side-drawer" aria-label="曲库搜索与侧栏面板">
          {activeNav === "gear" ? (
            <div className="drawer-gear-panel">
              <div className="drawer-head">
                <h2 className="drawer-title">我的吉他与效果器</h2>
                <button
                  type="button"
                  className="icon-mini-btn"
                  onClick={() => setActiveNav("workbench")}
                  title="返回工作台"
                >
                  <X size={15} />
                </button>
              </div>
              <p className="drawer-desc">
                切换配置后，右侧当前歌曲的拾音器档位、均衡补偿与串联建议将实时重新翻译。
              </p>

              <div className="drawer-field">
                <label htmlFor="gear-pickup">吉他拾音器布局</label>
                <select
                  id="gear-pickup"
                  className="studio-select"
                  value={gear.guitar_pickup_config}
                  onChange={(e) =>
                    handleGearChange({ ...gear, guitar_pickup_config: e.target.value as PickupConfig })
                  }
                >
                  <option value="SSS">SSS 单单单 (Stratocaster)</option>
                  <option value="HSS">HSS 单单双 (全能流行/摇滚)</option>
                  <option value="HH">HH 双双线圈 (Les Paul / 金属)</option>
                  <option value="P90">P90 肥大单线圈</option>
                </select>
              </div>

              <div className="drawer-field">
                <label htmlFor="gear-type">效果器 / 音箱类型</label>
                <select
                  id="gear-type"
                  className="studio-select"
                  value={gear.gear_type}
                  onChange={(e) =>
                    handleGearChange({ ...gear, gear_type: e.target.value as GearType })
                  }
                >
                  <option value="entry_multi_fx">入门综合效果器</option>
                  <option value="practice_amp">练习音箱</option>
                  <option value="amp_sim">声卡 + 软效果器</option>
                  <option value="pedalboard">实体单块链</option>
                </select>
              </div>

              <div className="drawer-field">
                <label htmlFor="gear-model">常用型号备注</label>
                <input
                  id="gear-model"
                  className="studio-input"
                  value={gear.gear_model_hint || ""}
                  placeholder="如 NUX MG-300 / Boss Katana"
                  onChange={(e) => setGear({ ...gear, gear_model_hint: e.target.value })}
                  onBlur={() => handleGearChange(gear)}
                />
              </div>

              <div className="drawer-sys-card">
                <div className="drawer-sys-row">
                  <span>推理引擎</span>
                  <strong className="mono">
                    {health?.gpu_name ? health.gpu_name.replace("NVIDIA GeForce ", "") : "CPU"}
                  </strong>
                </div>
                <div className="drawer-sys-row">
                  <span>音色路由框架</span>
                  <strong className="mono">ToneRouter v2.1</strong>
                </div>
                {health?.learned_model_metrics && (
                  <div className="drawer-sys-row">
                    <span>8 风格学习模型</span>
                    <strong className="mono">
                      OOF {(health.learned_model_metrics.window_oof_top1_acc * 100).toFixed(0)}%
                    </strong>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="drawer-library-panel">
              <div className="drawer-head">
                <h2 className="drawer-title">
                  {activeNav === "favorites" || drawerFavOnly ? "我的收藏夹" : "乐谱与曲库"}
                </h2>
                <button
                  type="button"
                  className="icon-mini-btn"
                  onClick={() => refreshLibrary(false)}
                  title="刷新曲库"
                >
                  <RefreshCw size={14} />
                </button>
              </div>

              {/* Search by Song Title or Band Name */}
              <div className="drawer-search-box">
                <Search size={14} className="search-icon" />
                <input
                  ref={searchInputRef}
                  type="text"
                  className="drawer-search-input"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="搜歌名/乐队 (如 夜鹿 / Beyond / 孤独摇滚)"
                  aria-label="按歌名或乐队搜索乐谱"
                />
                {searchQuery && (
                  <button
                    type="button"
                    className="search-clear-btn"
                    onClick={() => setSearchQuery("")}
                    aria-label="清空搜索"
                  >
                    <X size={13} />
                  </button>
                )}
              </div>

              {/* Quick Filter Row */}
              <div className="drawer-filter-row">
                <button
                  type="button"
                  className={`drawer-pill ${!drawerFavOnly && activeNav !== "favorites" ? "is-active" : ""}`}
                  onClick={() => {
                    setDrawerFavOnly(false);
                    if (activeNav === "favorites") setActiveNav("workbench");
                  }}
                >
                  全部 <span className="mono">{library.analyzed.length}</span>
                </button>
                <button
                  type="button"
                  className={`drawer-pill ${drawerFavOnly || activeNav === "favorites" ? "is-active" : ""}`}
                  onClick={() => setDrawerFavOnly((v) => !v)}
                >
                  <Heart size={11} />
                  <span>收藏</span>
                  <span className="mono">{favCount}</span>
                </button>
                <button
                  type="button"
                  className={`drawer-pill ${onlyWithTabs ? "is-active" : ""}`}
                  onClick={() => setOnlyWithTabs((v) => !v)}
                >
                  带谱
                </button>
              </div>

              {/* Compact 8-Style Selector */}
              <div className="drawer-style-select">
                <select
                  className="studio-select compact"
                  value={styleFilter}
                  onChange={(e) => setStyleFilter(e.target.value)}
                  aria-label="按八大电吉他风格筛选"
                >
                  <option value="all">全部八大主流风格</option>
                  {library.styles.map((st) => (
                    <option key={st.style_id} value={st.style_id}>
                      {st.name_zh}
                    </option>
                  ))}
                </select>
              </div>

              {/* Scrollable Track List with Favorites */}
              <div className="drawer-track-list">
                {filteredSongs.length === 0 ? (
                  <div className="drawer-empty">
                    <p>
                      {drawerFavOnly || activeNav === "favorites"
                        ? "收藏夹还是空的，点击任意曲目右侧爱心即可收藏。"
                        : `未找到匹配「${searchQuery}」的乐谱`}
                    </p>
                    {(searchQuery || styleFilter !== "all" || drawerFavOnly) && (
                      <button
                        type="button"
                        className="btn-ghost compact"
                        onClick={() => {
                          setSearchQuery("");
                          setStyleFilter("all");
                          setDrawerFavOnly(false);
                          setOnlyWithTabs(false);
                        }}
                      >
                        重置筛选
                      </button>
                    )}
                  </div>
                ) : (
                  filteredSongs.map((item) => {
                    const isFav = favoriteIds.has(item.result_id);
                    const isSel = result?.result_id === item.result_id;
                    return (
                      <div
                        key={item.result_id}
                        role="button"
                        tabIndex={0}
                        className={`drawer-track-row ${isSel ? "is-selected" : ""}`}
                        onClick={() => openResult(item.result_id, true)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            openResult(item.result_id, true);
                          }
                        }}
                      >
                        <div className="drawer-track-info">
                          <div className="drawer-track-title" title={item.title}>
                            {item.title}
                          </div>
                          <div className="drawer-track-sub">
                            <span className="drawer-artist">{item.artist_name || item.style_name.split(" / ")[0]}</span>
                            <span className="mono drawer-track-stats">
                              {item.tab_page_count > 0 ? `${item.tab_page_count}P` : "音频"} · {item.bpm.toFixed(0)} BPM
                            </span>
                          </div>
                        </div>
                        <button
                          type="button"
                          className={`fav-btn ${isFav ? "is-fav" : ""}`}
                          onClick={(e) => handleToggleFavorite(item.result_id, e)}
                          title={isFav ? "取消收藏" : "加入收藏夹"}
                          aria-label={isFav ? "取消收藏" : "加入收藏夹"}
                        >
                          <Heart size={14} fill={isFav ? "currentColor" : "none"} />
                        </button>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </aside>
      )}

      {/* Zone 3: Main Right Workspace (Streamlined Topbar + Scrollable Studio Canvas) */}
      <div className="workspace-column">
        <header className="workspace-topbar">
          {/* Quick Global Search Pill (mirrors reference screenshot top-left search) */}
          <div className="topbar-search">
            <Search size={14} className="search-icon" />
            <input
              type="text"
              className="topbar-search-input"
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                if (!drawerOpen && activeNav === "workbench") {
                  setDrawerOpen(true);
                }
              }}
              placeholder="搜索歌名、乐队或音色 (按 / 快捷聚焦)…"
              aria-label="顶部全局搜索乐谱"
            />
            {searchQuery && (
              <button
                type="button"
                className="search-clear-btn"
                onClick={() => setSearchQuery("")}
                aria-label="清空搜索"
              >
                <X size={13} />
              </button>
            )}
          </div>

          {/* Now Playing Pill Card (mirrors reference screenshot top-center player card) */}
          {result && (
            <div className="now-playing-pill">
              <button
                type="button"
                className={`fav-btn ${isCurrentFav ? "is-fav" : ""}`}
                onClick={() => handleToggleFavorite(result.result_id)}
                title={isCurrentFav ? "移出收藏夹" : "收藏当前曲目"}
                aria-label="收藏当前曲目"
              >
                <Heart size={15} fill={isCurrentFav ? "currentColor" : "none"} />
              </button>
              <div className="now-playing-meta">
                <span className="now-playing-title" title={result.title}>
                  {result.title}
                </span>
                <span className="now-playing-sub">
                  {activeSongMeta?.artist_name || result.style_name || "ToneCraft"} ·{" "}
                  <span className="mono">{fmtTime(result.analysis.duration_sec)}</span>
                </span>
              </div>
              <div className="track-switcher compact" role="tablist" aria-label="试听音轨切换">
                <button
                  type="button"
                  className={`track-btn ${trackMode === "original" ? "is-active" : ""}`}
                  onClick={() => switchTrack("original")}
                >
                  原曲
                </button>
                <button
                  type="button"
                  className={`track-btn ${trackMode === "guitar" ? "is-active" : ""}`}
                  onClick={() => switchTrack("guitar")}
                >
                  纯吉他
                </button>
                <button
                  type="button"
                  className={`track-btn ${trackMode === "backing" ? "is-active" : ""}`}
                  onClick={() => switchTrack("backing")}
                >
                  消音伴奏
                </button>
              </div>
            </div>
          )}

          {/* Compact Clickable Gear Indicator -> Opens Gear Sidebar */}
          <button
            type="button"
            className={`topbar-gear-pill ${activeNav === "gear" ? "is-active" : ""}`}
            onClick={() => handleNavClick("gear")}
            title="点击配置我的吉他拾音器与效果器"
          >
            <Sliders size={13} />
            <span className="mono">{gear.guitar_pickup_config}</span>
            <span className="gear-sep">·</span>
            <span>{gear.gear_model_hint || "设备"}</span>
          </button>
        </header>

        {/* Keep audio element mounted across navigation tabs so playback never drops */}
        {result && (
          <audio
            ref={audioRef}
            src={activeAudioUrl}
            onTimeUpdate={handleTimeUpdate}
            onEnded={() => setIsPlaying(false)}
          />
        )}

        <main className="workspace-scroll">
          <div className="workspace-inner">
            {errorMsg && <div className="inline-error">{errorMsg}</div>}

            {activeJob && activeJob.status !== "done" && activeJob.status !== "error" && (
              <div className="job-banner">
                <div className="job-banner-top">
                  <strong>{activeJob.message}</strong>
                  <span className="mono">{activeJob.progress}%</span>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${activeJob.progress}%` }} />
                </div>
              </div>
            )}

            {/* VIEW A: Full Grid Library or Favorites Gallery */}
            {(activeNav === "library" || activeNav === "favorites") && (
              <section className="showcase-card">
                <div className="showcase-head">
                  <div className="showcase-title-row">
                    <h2 className="section-heading">
                      {activeNav === "favorites" ? "我的收藏夹" : "八大主流风格 · 同步六线谱曲库"}
                    </h2>
                    <span className="showcase-count">
                      匹配 <span className="mono">{filteredSongs.length}</span> 首
                      {activeNav !== "favorites" && (
                        <>
                          {" "}
                          · 共 <span className="mono">{tabSongsCount}</span> 首带谱
                        </>
                      )}
                    </span>
                  </div>
                  <div className="rack-actions">
                    {activeNav !== "favorites" && (
                      <button
                        type="button"
                        className={`btn-ghost compact ${onlyWithTabs ? "is-active" : ""}`}
                        onClick={() => setOnlyWithTabs((v) => !v)}
                      >
                        <span>{onlyWithTabs ? "仅看带六线谱" : "显示全部"}</span>
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn-ghost compact"
                      onClick={() => handleNavClick("import")}
                    >
                      <UploadCloud size={14} />
                      <span>导入本地音视频</span>
                    </button>
                  </div>
                </div>

                <div className="style-filter-bar" role="tablist" aria-label="按电吉他风格筛选">
                  <button
                    type="button"
                    className={`style-chip ${styleFilter === "all" ? "is-active" : ""}`}
                    onClick={() => setStyleFilter("all")}
                  >
                    全部风格
                  </button>
                  {library.styles.map((st) => (
                    <button
                      key={st.style_id}
                      type="button"
                      className={`style-chip ${styleFilter === st.style_id ? "is-active" : ""}`}
                      onClick={() => setStyleFilter(st.style_id)}
                    >
                      {st.short_zh}
                    </button>
                  ))}
                </div>

                {filteredSongs.length === 0 ? (
                  <div className="empty-gallery">
                    <Heart size={28} />
                    <h3>
                      {activeNav === "favorites"
                        ? "收藏夹暂无曲目"
                        : `没有找到包含「${searchQuery}」的乐谱`}
                    </h3>
                    <p>
                      {activeNav === "favorites"
                        ? "在曲库或工作台点击任意曲目的爱心图标，即可将常用练习谱加入收藏夹。"
                        : "尝试搜索乐队中文/英文名（如 Yorushika、夜鹿、Beyond、AC/DC、孤独摇滚、五月天）。"}
                    </p>
                    <button
                      type="button"
                      className="btn-secondary compact"
                      onClick={() => {
                        setSearchQuery("");
                        setStyleFilter("all");
                        setActiveNav("library");
                      }}
                    >
                      浏览全部曲库
                    </button>
                  </div>
                ) : (
                  <div className="tab-showcase-grid">
                    {filteredSongs.map((item) => {
                      const isFav = favoriteIds.has(item.result_id);
                      return (
                        <div
                          key={item.result_id}
                          role="button"
                          tabIndex={0}
                          className={`tab-song-card ${result?.result_id === item.result_id ? "is-selected" : ""}`}
                          onClick={() => openResult(item.result_id, true)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              openResult(item.result_id, true);
                            }
                          }}
                        >
                          <div className={`tab-card-thumb ${item.tab_thumb_url ? "" : "no-tab"}`}>
                            {item.tab_thumb_url ? (
                              <img src={item.tab_thumb_url} alt={`${item.title} 六线谱预览`} />
                            ) : (
                              <span>纯音频分析</span>
                            )}
                            <button
                              type="button"
                              className={`card-fav-btn ${isFav ? "is-fav" : ""}`}
                              onClick={(e) => handleToggleFavorite(item.result_id, e)}
                              title={isFav ? "取消收藏" : "收藏此谱"}
                              aria-label={isFav ? "取消收藏" : "收藏此谱"}
                            >
                              <Heart size={13} fill={isFav ? "currentColor" : "none"} />
                            </button>
                          </div>
                          <div className="tab-card-top">
                            <span className="style-tag-mini">
                              {item.artist_name || item.style_name.split(" / ")[0]}
                            </span>
                            {item.tab_page_count > 0 && (
                              <span className="tab-page-count mono">{item.tab_page_count} 页谱</span>
                            )}
                          </div>
                          <span className="tab-card-title" title={item.title}>
                            {item.title}
                          </span>
                          <div className="tab-card-meta mono">
                            <span>{fmtTime(item.duration_sec)}</span>
                            <span>·</span>
                            <span>{item.bpm.toFixed(0)} BPM</span>
                            <span>·</span>
                            <span>{item.segment_count} 段</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            )}

            {/* VIEW B: Dedicated Import & Local Queue View */}
            {activeNav === "import" && (
              <section className="showcase-card">
                <div className="showcase-head">
                  <div className="showcase-title-row">
                    <h2 className="section-heading">导入本地 MP3 / 带谱 MP4</h2>
                    <span className="showcase-count">离线 RTX GPU 分轨 · 自动提取同步六线谱</span>
                  </div>
                </div>
                <div className="import-row standalone">
                  <div>
                    <div
                      className={`dropzone-inner ${dragging ? "is-dragging" : ""}`}
                      onClick={() => fileInputRef.current?.click()}
                      onDragOver={(e) => {
                        e.preventDefault();
                        setDragging(true);
                      }}
                      onDragLeave={() => setDragging(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setDragging(false);
                        const f = e.dataTransfer.files?.[0];
                        if (f) startUploadFile(f);
                      }}
                    >
                      <UploadCloud size={28} />
                      <h3>拖入本地 MP3 或带谱 MP4</h3>
                      <p>自动分离纯吉他与消音伴奏、用 ToneRouter v2.1 推导分段调参并裁剪同步六线谱。</p>
                      <span className="btn-secondary compact">选择本地文件</span>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".mp3,.mp4,.wav,.m4a,.flac,.mkv,.mov"
                        style={{ display: "none" }}
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) startUploadFile(f);
                        }}
                      />
                    </div>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={extractTabs}
                        onChange={(e) => setExtractTabs(e.target.checked)}
                      />
                      <span>MP4 视频自动提取同步高清六线谱</span>
                    </label>
                    <div className="sep-engine-row">
                      <span className="sep-engine-label">吉他分离引擎</span>
                      <select
                        className="studio-select compact"
                        value={separationMode}
                        onChange={(e) => setSeparationMode(e.target.value as SeparationMode)}
                        aria-label="选择导入音频的吉他分离引擎"
                      >
                        <option value="roformer_cascade">高精级联 · 最强抗人声 (推荐)</option>
                        <option value="bs_roformer_sw">BS-RoFormer-SW · 均衡高精</option>
                        <option value="htdemucs_6s">Demucs 6轨 · 极速兼容</option>
                      </select>
                    </div>
                  </div>

                  <div className="local-queue-box">
                    <h4>test/ 目录本地素材（{library.local_files.length}）</h4>
                    <div className="local-queue-list tall">
                      {library.local_files.map((lf) => (
                        <button
                          key={lf.path}
                          type="button"
                          className="local-file-row"
                          onClick={() => startLocalFile(lf.path, lf.name)}
                        >
                          <span className="local-file-name" title={lf.name}>
                            {lf.name}
                          </span>
                          <span className="mono" style={{ color: "var(--color-ink-muted)", fontSize: "11px" }}>
                            {lf.size_mb} MB
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </section>
            )}

            {/* VIEW C: Active Song Studio Workbench */}
            {(activeNav === "workbench" || activeNav === "gear") && result && selectedSeg && (
              <>
                {/* Crisp DAW Metric Header Strip (inspired by reference screenshot) */}
                <section className="kpi-strip">
                  <div className="kpi-item">
                    <span className="kpi-label">调性</span>
                    <strong className="kpi-value">{result.analysis.key_hint}</strong>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">BPM</span>
                    <strong className="kpi-value mono">{result.analysis.bpm.toFixed(0)}</strong>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">时长</span>
                    <strong className="kpi-value mono">{fmtTime(result.analysis.duration_sec)}</strong>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">音色分段</span>
                    <strong className="kpi-value mono">{segments.length} 段</strong>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">同步六线谱</span>
                    <strong className="kpi-value mono">
                      {result.tabs?.has_tab_overlay ? `${result.tabs.pages.length} 页` : "纯音频"}
                    </strong>
                  </div>
                  <div className="kpi-item kpi-wide">
                    <span className="kpi-label">当前段落音色</span>
                    <strong className="kpi-value kpi-truncate" title={selectedSeg.matched_anchor_name}>
                      {selectedSeg.segment_id} · {selectedSeg.matched_anchor_name}
                    </strong>
                  </div>
                </section>

                {/* Primary Studio View Switcher: Multi-Track DAW Mixer <-> Tone & TAB Workbench */}
                <div className="studio-view-switcher" role="tablist" aria-label="主工作区视图切换">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={workbenchView === "stems"}
                    className={`view-switch-tab ${workbenchView === "stems" ? "is-active" : ""}`}
                    onClick={() => {
                      if (audioRef.current) audioRef.current.pause();
                      setIsPlaying(false);
                      setWorkbenchView("stems");
                    }}
                  >
                    <Layers size={15} />
                    <span>多轨分轨台</span>
                    <span className="tab-count-pill mono">
                      {result.has_full_stems ? `${result.stems?.length || 6}轨` : "可升6轨"}
                    </span>
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={workbenchView === "tone"}
                    className={`view-switch-tab ${workbenchView === "tone" ? "is-active" : ""}`}
                    onClick={() => setWorkbenchView("tone")}
                  >
                    <Sliders size={15} />
                    <span>音色参数 · 六线谱工作台</span>
                  </button>
                  <div className="view-switch-right">
                    <span className="sep-badge">
                      引擎: {SEPARATION_SHORT_BADGE[result.separation_mode || "htdemucs_6s"]}
                    </span>
                  </div>
                </div>

                {workbenchView === "stems" ? (
                  <MultiTrackMixer
                    resultId={result.result_id}
                    songTitle={result.title}
                    bpm={result.analysis.bpm}
                    durationSec={result.analysis.duration_sec}
                    stems={result.stems || []}
                    hasFullStems={Boolean(result.has_full_stems)}
                    separationMode={separationMode}
                    activeSeparationMode={result.separation_mode}
                    segments={segments}
                    selectedSegIdx={selectedSegIdx}
                    tabs={result.tabs?.has_tab_overlay ? result.tabs.pages : undefined}
                    sourceVideoUrl={result.media.source_video_url}
                    isBusy={Boolean(activeJob)}
                    onSelectSegment={(idx) => setSelectedSegIdx(idx)}
                    onChangeSeparationMode={setSeparationMode}
                    onRequestReseparate={handleReseparateCurrent}
                    onTimeSync={(t) => setCurrentTime(t)}
                  />
                ) : (
                  <>
                {/* Transport + Real SVG Waveform Timeline */}
                <section className="transport-card">
                  <div className="transport-controls">
                    <button type="button" className="btn-primary" onClick={togglePlay}>
                      {isPlaying ? <Pause size={15} /> : <Play size={15} />}
                      <span>{isPlaying ? "暂停" : "播放"}</span>
                    </button>
                    <span className="time-readout mono">
                      {fmtTime(currentTime)} / {fmtTime(result.analysis.duration_sec)}
                    </span>
                    <button
                      type="button"
                      className={`btn-ghost compact ${loopSegment ? "is-active" : ""}`}
                      onClick={() => setLoopSegment((v) => !v)}
                    >
                      <Repeat size={14} />
                      <span>{loopSegment ? `循环 ${selectedSeg.segment_id}` : "单段循环"}</span>
                    </button>
                    <select
                      className="studio-select compact mono"
                      value={playbackRate}
                      onChange={(e) => setPlaybackRate(Number(e.target.value))}
                      aria-label="播放速度"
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
                      title={`按 ${Math.round(result.analysis.bpm * playbackRate)} BPM 同步发出节拍器响声`}
                    >
                      <Volume2 size={13} />
                      <span>{metronomeOn ? "节拍器开" : "节拍器"}</span>
                    </button>
                    <div className="ab-loop-group" role="group" aria-label="自由 A-B 区间复读">
                      <button
                        type="button"
                        className={`ab-btn mono ${loopA !== null ? "is-set" : ""}`}
                        onClick={() => {
                          setLoopA(currentTime);
                          if (loopB !== null && loopB <= currentTime + 0.3) setLoopB(null);
                        }}
                        title="将当前播放点设为循环起点 A"
                      >
                        {loopA !== null ? `A ${fmtTime(loopA).slice(0, 5)}` : "设A"}
                      </button>
                      <button
                        type="button"
                        className={`ab-btn mono ${loopB !== null ? "is-set" : ""}`}
                        disabled={loopA === null}
                        onClick={() => {
                          if (loopA !== null && currentTime > loopA + 0.3) {
                            setLoopB(currentTime);
                            seekTo(loopA);
                          }
                        }}
                        title="将当前播放点设为循环终点 B 并立即进入 A-B 复读"
                      >
                        {loopB !== null ? `B ${fmtTime(loopB).slice(0, 5)}` : "设B"}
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
                    <div className="sep-upgrade-group" title={result.separation_label || "当前歌曲分离引擎"}>
                      <span
                        className={`sep-badge ${
                          result.separation_mode === "roformer_cascade" || result.separation_mode === "bs_roformer_sw"
                            ? "is-sota"
                            : ""
                        }`}
                      >
                        当前: {SEPARATION_SHORT_BADGE[result.separation_mode || "htdemucs_6s"]}
                      </span>
                      <select
                        className="studio-select compact"
                        value={separationMode}
                        onChange={(e) => setSeparationMode(e.target.value as SeparationMode)}
                        aria-label="分离引擎模式"
                      >
                        <option value="roformer_cascade">高精级联 (最强抗人声)</option>
                        <option value="bs_roformer_sw">BS-RoFormer-SW (均衡)</option>
                        <option value="htdemucs_6s">Demucs 6轨 (极速)</option>
                      </select>
                      <button
                        type="button"
                        className="btn-secondary compact"
                        onClick={handleReseparateCurrent}
                        disabled={Boolean(activeJob)}
                        title="用选中的 RoFormer 引擎重新分离当前歌曲，显著改善高潮人声段电吉他清晰度"
                      >
                        <RefreshCw size={13} />
                        <span>高精重分离</span>
                      </button>
                    </div>
                  </div>

                  <WaveformTimeline
                    peaks={result.waveform_peaks || []}
                    durationSec={result.analysis.duration_sec}
                    currentTime={currentTime}
                    isPlaying={isPlaying}
                    audioRef={audioRef}
                    segments={segments}
                    selectedSegIdx={selectedSegIdx}
                    segColors={SEG_SHADES}
                    loopA={loopA}
                    loopB={loopB}
                    onSeek={seekTo}
                    onSelectSegment={(idx, startSec) => {
                      setSelectedSegIdx(idx);
                      seekTo(startSec);
                    }}
                  />
                </section>

                {result.tabs?.has_tab_overlay && result.tabs.pages.length > 0 ? (
                  <SyncTabViewer
                    resultId={result.result_id}
                    songTitle={result.title}
                    bpm={result.analysis.bpm}
                    pages={result.tabs.pages}
                    segments={segments}
                    currentTime={currentTime}
                    isPlaying={isPlaying}
                    playbackRate={playbackRate}
                    sourceVideoUrl={result.media.source_video_url}
                    onSeek={seekTo}
                  />
                ) : (
                  <AudioTabViewer
                    resultId={result.result_id}
                    songTitle={result.title}
                    currentTime={currentTime}
                    onSeek={seekTo}
                  />
                )}

                <PedalboardRack
                  recipe={selectedSeg.signal_chain}
                  segmentKey={`${result.result_id}_${selectedSeg.segment_id}`}
                  songTitle={result.title}
                  resultId={result.result_id}
                  segmentStartSec={selectedSeg.start_sec}
                  segmentEndSec={selectedSeg.end_sec}
                />

                <section className="detail-grid">
                  <div className="coaching-card">
                    <div className="card-title-row">
                      <h3 className="section-heading">
                        {selectedSeg.segment_id} 调音建议 · {selectedSeg.matched_anchor_name}
                      </h3>
                      <span className="neutral-badge">{selectedSeg.playing_texture}</span>
                    </div>
                    <div className="coaching-list">
                      <div className="coach-block">
                        <strong>核心摘要</strong>
                        <p>{selectedSeg.gear_advice.summary_zh}</p>
                      </div>
                      <div className="coach-block">
                        <strong>拾音器与琴体旋钮</strong>
                        <p>{selectedSeg.gear_advice.pickup_tip}</p>
                      </div>
                      <div className="coach-block">
                        <strong>参数推导依据</strong>
                        <p>
                          Boost：{selectedSeg.signal_chain.boost.reason}
                          <br />
                          压缩：{selectedSeg.signal_chain.compressor.reason}
                          <br />
                          均衡：{selectedSeg.signal_chain.amp.eq_reason}
                        </p>
                      </div>
                      {selectedSeg.gear_advice.knob_adjustments.length > 0 && (
                        <div className="coach-block">
                          <strong>针对 {gear.guitar_pickup_config} 拾音器的补偿</strong>
                          <p>{selectedSeg.gear_advice.knob_adjustments.join("；")}</p>
                        </div>
                      )}
                      {selectedSeg.gear_advice.substitution_tips.length > 0 && (
                        <div className="coach-block">
                          <strong>串联顺序与设备替代</strong>
                          <p>{selectedSeg.gear_advice.substitution_tips.join(" ")}</p>
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="telemetry-card">
                    <div className="card-title-row">
                      <h3 className="section-heading">{selectedSeg.segment_id} 声学实测指标</h3>
                      {result.media.diagnostic_plot_url && (
                        <button
                          type="button"
                          className="btn-ghost compact"
                          onClick={() => setZoomPlot(true)}
                        >
                          <Maximize2 size={13} />
                          <span>完整诊断图</span>
                        </button>
                      )}
                    </div>
                    <div className="metrics-grid">
                      <div className="metric-cell">
                        <span>失真 / 增益指数</span>
                        <strong className="mono">{selectedSeg.dsp_features.gain_score.toFixed(1)} / 10</strong>
                      </div>
                      <div className="metric-cell">
                        <span>动态波峰因数 (Crest)</span>
                        <strong className="mono">{selectedSeg.dsp_features.crest_factor_db.toFixed(1)} dB</strong>
                      </div>
                      <div className="metric-cell">
                        <span>中频凸起 / 歌内跃升</span>
                        <strong className="mono">
                          {selectedSeg.dsp_features.mid_hump_ratio_db >= 0 ? "+" : ""}
                          {selectedSeg.dsp_features.mid_hump_ratio_db.toFixed(1)} /{" "}
                          {selectedSeg.dsp_features.within_song_mid_jump_db >= 0 ? "+" : ""}
                          {selectedSeg.dsp_features.within_song_mid_jump_db.toFixed(1)} dB
                        </strong>
                      </div>
                      <div className="metric-cell">
                        <span>混响尾音 (RT60)</span>
                        <strong className="mono">{selectedSeg.dsp_features.rt60_proxy_sec.toFixed(2)} s</strong>
                      </div>
                      <div className="metric-cell">
                        <span>中高频频谱对比度</span>
                        <strong className="mono">{selectedSeg.dsp_features.spectral_contrast_midhigh.toFixed(1)} dB</strong>
                      </div>
                      <div className="metric-cell">
                        <span>中位音高 / 匹配度</span>
                        <strong className="mono">
                          {selectedSeg.dsp_features.median_f0_hz.toFixed(0)} Hz ·{" "}
                          {(selectedSeg.match_score * 100).toFixed(0)}%
                        </strong>
                      </div>
                    </div>

                    <InlineEQChart ltasBandsDb={selectedSeg.dsp_features.ltas_bands_db} />
                  </div>
                </section>
                  </>
                )}
              </>
            )}

            <footer className="studio-footer">
              <span>ToneCraft Studio · ToneRouter v2.1 · BS-RoFormer 6-Stem · Pedalboard · Qwen2.5-VL</span>
              <span className="mono">/ 搜索 · Space 播放 · 1/2/3 切轨 · ←/→ 5s · L 循环</span>
            </footer>
          </div>
        </main>
      </div>

      {zoomPlot && result?.media.diagnostic_plot_url && (
        <div className="modal-backdrop" onClick={() => setZoomPlot(false)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-bar">
              <span>完整 4 联 DSP 诊断报告</span>
              <button type="button" className="btn-ghost compact" onClick={() => setZoomPlot(false)}>
                <X size={16} />
              </button>
            </div>
            <img src={result.media.diagnostic_plot_url} alt="诊断图大图" className="modal-img" />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
