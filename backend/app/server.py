from __future__ import annotations

import gc
import hmac
import json
import os
import re
import signal
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app.adapter.gear_translator import translate_recipe_to_gear
from app.audio.previewer import TonePreviewRequest, render_preview_wav_bytes
from app.audio.separator import (
    ALL_STEM_IDS,
    MODE_LABELS,
    STEM_LABELS_ZH,
    SeparationMode,
    available_separation_modes,
    compute_stem_peaks,
)
from app.pipeline import analyze_song
from app.schemas.tone import GearProfile, SongAnalysisResult
from app.tone_db.style_learner import STYLE_META, get_learned_style_model
from app.user_presets import SavePresetRequest, delete_user_preset, list_user_presets, save_user_preset
from app.video.tab_extractor import extract_tab_pages_from_video
from app.visualization.diagnostic_plot import save_diagnostic_plot

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
DATA_DIR = BACKEND_ROOT / "data"
OUTPUTS_DIR = DATA_DIR / "outputs"
UPLOADS_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "cache"
TEST_DIR = PROJECT_ROOT / "test"

ALLOWED_MEDIA_ROOTS = [DATA_DIR.resolve(), TEST_DIR.resolve()]
ALLOWED_SERVE_EXTS = {".wav", ".mp3", ".mp4", ".m4a", ".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_AUDIO_VIDEO_EXTS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".mkv", ".mov"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB hard safety cap against disk/RAM exhaustion
MAX_JOBS_RETAINED = 50

ALLOWED_CORS_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:8765",
    "http://localhost:8765",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
]

ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]", "testserver"}
_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

app = FastAPI(title="ToneCraft — 电吉他音色分析与谱面同步引擎", version="0.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-ToneCraft-Token", "Range"],
)


def _get_api_token() -> Optional[str]:
    tok = os.environ.get("TONECRAFT_API_TOKEN", "").strip()
    return tok if tok else None


def _extract_host_without_port(host_header: str) -> str:
    h = host_header.strip().lower()
    if h.startswith("["):
        # IPv6 literal e.g. [::1]:8765
        end = h.find("]")
        return h[: end + 1] if end > 0 else h
    return h.split(":", 1)[0]


@app.middleware("http")
async def security_guard_middleware(request: Request, call_next):
    # 1. Anti-DNS-Rebinding Host header validation
    host_hdr = request.headers.get("host", "")
    if host_hdr:
        hostname = _extract_host_without_port(host_hdr)
        if hostname not in ALLOWED_HOSTS:
            return JSONResponse(status_code=403, content={"detail": "Forbidden host header"})

    # 2. Per-session Desktop Auth Token enforcement (when launched by Tauri Desktop shell)
    required_token = _get_api_token()
    if (
        required_token
        and request.method != "OPTIONS"
        and request.url.path.startswith("/api/")
        and request.url.path != "/api/health"
    ):
        provided = (
            request.headers.get("x-tonecraft-token")
            or request.query_params.get("token")
            or ""
        )
        if not hmac.compare_digest(provided, required_token):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized desktop session token"})

    response = await call_next(request)
    # 3. Hardened HTTP security headers
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/api/") and request.url.path != "/api/media/file":
        response.headers.setdefault("Cache-Control", "no-store")
    return response


# Single-worker GPU executor so concurrent jobs never OOM consumer GPU VRAM
_executor = ThreadPoolExecutor(max_workers=1)
_jobs_lock = threading.Lock()
_jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def _media_url(path: Path | str) -> str:
    return f"/api/media/file?path={quote(str(Path(path).resolve()), safe='')}"


def _has_unsafe_path_syntax(raw_path: str) -> bool:
    if not raw_path or "\x00" in raw_path:
        return True
    # Block UNC network shares (\\server\share or //server/share)
    if raw_path.startswith("\\\\") or raw_path.startswith("//"):
        return True
    # Block NTFS Alternate Data Streams (e.g. file.wav:secret.txt); allow single drive colon C:\
    rest = raw_path[2:] if len(raw_path) >= 2 and raw_path[1] == ":" else raw_path
    if ":" in rest:
        return True
    return False


def _is_within_allowed_roots(target: Path, raw_str: Optional[str] = None) -> bool:
    try:
        if raw_str is not None and _has_unsafe_path_syntax(raw_str):
            return False
        if _has_unsafe_path_syntax(str(target)):
            return False
        resolved = target.resolve(strict=False)
        return any(resolved.is_relative_to(root) for root in ALLOWED_MEDIA_ROOTS)
    except Exception:
        return False


def _safe_output_dir(result_id: str) -> Path:
    """Resolve result_id strictly inside OUTPUTS_DIR, blocking path traversal and drive escapes."""
    if not result_id or _has_unsafe_path_syntax(result_id):
        raise HTTPException(status_code=400, detail="非法的曲目 ID")
    norm = result_id.replace("\\", "/").strip()
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise HTTPException(status_code=400, detail="非法的曲目 ID 路径")
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise HTTPException(status_code=400, detail="禁止路径穿越访问")

    base = OUTPUTS_DIR.resolve()
    candidate = (base / Path(*parts)).resolve(strict=False)
    if not candidate.is_relative_to(base) or candidate == base:
        raise HTTPException(status_code=400, detail="曲目路径越权")
    return candidate


def _sanitize_upload_filename(filename: Optional[str]) -> str:
    raw = (filename or "upload.mp3").replace("\\", "/").split("/")[-1]
    raw = raw.replace("\x00", "").strip()
    p = Path(raw)
    ext = p.suffix.lower()
    if ext not in ALLOWED_AUDIO_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式 ({ext or '无后缀'})，仅允许音视频文件: {', '.join(sorted(ALLOWED_AUDIO_VIDEO_EXTS))}",
        )
    # Keep CJK, alphanumeric, space, hyphen, underscore, parentheses
    stem = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\-\(\)（）\[\]【】 ]+", "_", p.stem).strip(" .")
    if not stem or stem.upper() in _WIN_RESERVED_NAMES:
        stem = f"track_{uuid.uuid4().hex[:6]}"
    stem = stem[:80]
    return f"{stem}{ext}"


def _evict_old_jobs_locked() -> None:
    while len(_jobs) > MAX_JOBS_RETAINED:
        # Prefer evicting oldest completed/errored jobs first
        evict_key = None
        for k, v in _jobs.items():
            if v.get("status") in ("done", "error"):
                evict_key = k
                break
        if evict_key is None:
            evict_key = next(iter(_jobs))
        _jobs.pop(evict_key, None)


@lru_cache(maxsize=64)
def _compute_waveform_peaks(wav_path_str: str, n_bins: int = 260) -> List[float]:
    """Compute lightweight normalized waveform amplitude peaks for crisp DAW-style timeline rendering."""
    p = Path(wav_path_str)
    if not p.exists():
        return []
    try:
        audio, _sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
        if len(mono) < n_bins:
            return [round(float(abs(v)), 3) for v in mono]
        stride = len(mono) // n_bins
        trimmed = mono[: stride * n_bins].reshape(n_bins, stride)
        peaks = np.max(np.abs(trimmed), axis=1)
        mx = float(np.max(peaks)) + 1e-8
        return [round(float(v / mx), 3) for v in peaks]
    except Exception:
        return []


def _infer_style_from_result_id(result_id: str, analysis: Dict[str, Any]) -> tuple[str, str]:
    sid = analysis.get("genre_style_id")
    sname = analysis.get("genre_style_name")
    if sid and sname:
        return str(sid), str(sname)
    parts = result_id.replace("\\", "/").split("/")
    for part in parts:
        if part in STYLE_META:
            return part, str(STYLE_META[part]["name_zh"])
    if "BV1rdPJznExJ" in result_id or "Hitchcock" in result_id or "閃光" in result_id:
        if "櫂" in result_id:
            return "01_pop_ballad_clean", str(STYLE_META["01_pop_ballad_clean"]["name_zh"])
        return "02_jrock_anime", str(STYLE_META["02_jrock_anime"]["name_zh"])
    return "custom", "自定义曲目"


def _update_job(job_id: str, **kwargs: Any) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(kwargs)


def _release_runtime_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_analysis_job(
    job_id: str,
    input_path: Path,
    gear: GearProfile,
    extract_tabs: bool,
    result_id: str,
    separation_mode: SeparationMode = "roformer_cascade",
    force_separate: bool = False,
) -> None:
    result = None
    diag = None
    try:
        out_dir = _safe_output_dir(result_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        mode_name = MODE_LABELS.get(separation_mode, separation_mode)
        _update_job(
            job_id,
            status="separating",
            progress=20,
            message=f"正在使用 {mode_name} 分离纯吉他轨...",
        )
        result, diag = analyze_song(
            input_path=input_path,
            gear_profile=gear,
            data_dir=DATA_DIR,
            skip_separation=False,
            force_separate=force_separate,
            separation_mode=separation_mode,
        )

        _update_job(job_id, status="analyzing", progress=68, message="正在生成分段诊断图与结构化调参方案...")
        (out_dir / "analysis_result.json").write_text(
            json.dumps(result.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_diagnostic_plot(result, diag, out_dir / "diagnostic_plot.png")

        # Free large audio arrays immediately before OpenCV video decoding to keep RAM low
        seg_dicts = [s.model_dump() for s in result.segments]
        del diag, result
        diag = None
        result = None
        _release_runtime_memory()

        is_video = input_path.suffix.lower() in {".mp4", ".mkv", ".mov"}
        if extract_tabs and is_video:
            _update_job(job_id, status="extracting_tabs", progress=82, message="正在用 OpenCV 自动定位并裁剪同步六线谱...")
            try:
                extract_tab_pages_from_video(
                    video_path=input_path,
                    output_dir=out_dir,
                    tone_segments=seg_dicts,
                )
            except Exception as tab_exc:
                print(f"[warn] Tab extraction failed for {input_path.name}: {tab_exc}")

        _update_job(
            job_id,
            status="done",
            progress=100,
            message="解析完成！",
            result_id=result_id,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            progress=100,
            message=f"解析失败: {exc}",
            error=str(exc),
        )
    finally:
        del result, diag
        _release_runtime_memory()


def _get_or_compute_tab_barlines(out_dir: Path, pages: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Compute and cache normalized vertical barline X coordinates (0..1) for BPM-locked TAB playhead."""
    cache_file = out_dir / "tab_barlines.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and len(cached) >= len(pages):
                return cached
        except Exception:
            pass

    bar_map: Dict[str, List[float]] = {}
    try:
        import cv2
        from app.video.tab_to_gp5 import _find_six_staff_lines, _find_vertical_barlines

        for page in pages:
            pid = str(page.get("page_id", ""))
            img_p = Path(page.get("image_path", ""))
            if not pid or not img_p.exists():
                continue
            raw_bytes = np.fromfile(str(img_p), dtype=np.uint8)
            gray = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.size == 0:
                continue
            # Invert dark-background TABs so barlines are dark ink
            if float(np.median(gray)) < 110.0:
                gray = 255 - gray
            h, w = gray.shape
            if w < 32 or h < 20:
                continue
            staff_ys, _ = _find_six_staff_lines(gray)
            bar_xs = _find_vertical_barlines(gray, staff_ys)
            norm = [round(float(np.clip(x / float(w), 0.0, 1.0)), 4) for x in bar_xs]
            if len(norm) >= 2:
                bar_map[pid] = norm

        if bar_map:
            cache_file.write_text(json.dumps(bar_map, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return bar_map


def _load_result_payload(result_id: str) -> Dict[str, Any]:
    out_dir = _safe_output_dir(result_id)
    analysis_path = out_dir / "analysis_result.json"
    if not analysis_path.exists():
        raise HTTPException(status_code=404, detail=f"未找到分析结果: {result_id}")

    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    source_path = Path(analysis["source_file"])
    cache_dir = CACHE_DIR / analysis["file_hash"]
    decoded_wav = cache_dir / "decoded.wav"
    style_id, style_name = _infer_style_from_result_id(result_id, analysis)

    waveform_peaks = _compute_waveform_peaks(analysis["guitar_stem_path"], n_bins=260)

    sep_mode = "htdemucs_6s"
    sep_label = MODE_LABELS["htdemucs_6s"]
    sep_meta_file = cache_dir / "separation_meta.json"
    if sep_meta_file.exists():
        try:
            sm = json.loads(sep_meta_file.read_text(encoding="utf-8"))
            sep_mode = str(sm.get("separation_mode", sep_mode))
            sep_label = str(sm.get("model_label", MODE_LABELS.get(sep_mode, sep_mode)))
        except Exception:
            pass

    def _versioned_media(p: Path | str) -> str:
        base = _media_url(p)
        try:
            mtime = int(Path(p).stat().st_mtime)
            return f"{base}&v={mtime}"
        except OSError:
            return base

    # Build multi-track stems list (6-stem DAW mixer when separated, 2-stem fallback for legacy songs)
    stems_dir = cache_dir / "stems"
    stems_peaks_file = cache_dir / "stems_peaks.json"
    stems_cached: Dict[str, Any] = {}
    if stems_peaks_file.exists():
        try:
            stems_cached = json.loads(stems_peaks_file.read_text(encoding="utf-8"))
        except Exception:
            stems_cached = {}

    encoded_res_id = "/".join(quote(part, safe="") for part in result_id.split("/"))
    stems_list: List[Dict[str, Any]] = []
    has_full_stems = False
    if stems_dir.exists() and (stems_dir / "drums.wav").exists() and (stems_dir / "vocals.wav").exists():
        has_full_stems = True
        for sid in ALL_STEM_IDS:
            swav = stems_dir / f"{sid}.wav"
            if not swav.exists():
                continue
            c_info = stems_cached.get(sid) or {}
            peaks = c_info.get("peaks")
            if not peaks:
                peaks, _ = compute_stem_peaks(swav, n_bins=260)
            stems_list.append(
                {
                    "id": sid,
                    "label_zh": STEM_LABELS_ZH.get(sid, sid),
                    "audio_url": _versioned_media(swav),
                    "download_url": f"/api/results/{encoded_res_id}/stems/{sid}/download",
                    "peaks": peaks,
                    "energy_pct": int(c_info.get("energy_pct", 0)),
                }
            )
    else:
        # Legacy 2-stem fallback (Guitar + Backing) until user clicks 6-Stem Upgrade
        gtr_p = Path(analysis["guitar_stem_path"])
        bak_p = Path(analysis["backing_stem_path"])
        if gtr_p.exists():
            stems_list.append(
                {
                    "id": "guitar",
                    "label_zh": "吉他",
                    "audio_url": _versioned_media(gtr_p),
                    "download_url": f"/api/results/{encoded_res_id}/stems/guitar/download",
                    "peaks": waveform_peaks,
                    "energy_pct": 50,
                }
            )
        if bak_p.exists():
            bak_peaks = _compute_waveform_peaks(str(bak_p), n_bins=260)
            stems_list.append(
                {
                    "id": "backing",
                    "label_zh": "其余伴奏",
                    "audio_url": _versioned_media(bak_p),
                    "download_url": f"/api/results/{encoded_res_id}/stems/backing/download",
                    "peaks": bak_peaks,
                    "energy_pct": 50,
                }
            )

    payload: Dict[str, Any] = {
        "result_id": result_id,
        "title": source_path.stem,
        "style_id": style_id,
        "style_name": style_name,
        "separation_mode": sep_mode,
        "separation_label": sep_label,
        "has_full_stems": has_full_stems,
        "stems": stems_list,
        "is_video": source_path.suffix.lower() in {".mp4", ".mkv", ".mov"},
        "waveform_peaks": waveform_peaks,
        "analysis": analysis,
        "media": {
            "original_audio_url": _versioned_media(decoded_wav if decoded_wav.exists() else source_path),
            "guitar_audio_url": _versioned_media(analysis["guitar_stem_path"]),
            "backing_audio_url": _versioned_media(analysis["backing_stem_path"]),
            "source_video_url": _media_url(source_path) if source_path.exists() and _is_within_allowed_roots(source_path) else None,
            "diagnostic_plot_url": _versioned_media(out_dir / "diagnostic_plot.png") if (out_dir / "diagnostic_plot.png").exists() else None,
        },
        "tabs": None,
    }

    tab_path = out_dir / "tab_timeline.json"
    if tab_path.exists():
        tab_data = json.loads(tab_path.read_text(encoding="utf-8"))
        pages_list = tab_data.get("pages", [])
        bar_map = _get_or_compute_tab_barlines(out_dir, pages_list)
        for page in pages_list:
            page["image_url"] = _media_url(page["image_path"])
            pid = str(page.get("page_id", ""))
            if pid in bar_map:
                page["bar_xs_norm"] = bar_map[pid]
        if tab_data.get("contact_sheet_path"):
            tab_data["contact_sheet_url"] = _media_url(tab_data["contact_sheet_path"])
        payload["tabs"] = tab_data

    return payload


def _dir_size_mb(root: Path) -> float:
    if not root.exists():
        return 0.0
    total = 0
    for f in root.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


@lru_cache(maxsize=1)
def _probe_gpu_without_loading_torch() -> tuple[bool, Optional[str]]:
    """Detect NVIDIA GPU via lightweight nvidia-smi so idle desktop browsing saves ~400 MB RAM."""
    import subprocess
    import sys

    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                return True, str(torch.cuda.get_device_name(0))
            return False, None
        except Exception:
            pass
    try:
        creationflags = 0x08000000 if os.name == "nt" else 0
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            creationflags=creationflags,
        ).decode("utf-8", errors="ignore").strip()
        if out:
            return True, out.splitlines()[0].strip()
    except Exception:
        pass
    return False, None


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    cuda_ok, gpu_name = _probe_gpu_without_loading_torch()
    model = get_learned_style_model()
    return {
        "status": "ok",
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "learned_model_ready": model.is_ready,
        "learned_model_metrics": model.metrics if model.is_ready else None,
        "token_protected": _get_api_token() is not None,
    }


@app.get("/api/presets")
def get_user_presets() -> Dict[str, Any]:
    return {"presets": list_user_presets(DATA_DIR)}


@app.post("/api/presets")
def create_user_preset(req: SavePresetRequest) -> Dict[str, Any]:
    try:
        item = save_user_preset(DATA_DIR, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"preset": item, "presets": list_user_presets(DATA_DIR)}


@app.delete("/api/presets/{preset_id}")
def remove_user_preset(preset_id: str) -> Dict[str, Any]:
    try:
        removed = delete_user_preset(DATA_DIR, preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not removed:
        raise HTTPException(status_code=404, detail="预设不存在")
    return {"deleted": preset_id, "presets": list_user_presets(DATA_DIR)}


@app.get("/api/system/storage")
def system_storage_info() -> Dict[str, Any]:
    """Report current process RSS memory, VRAM, and temporary cache/upload disk usage."""
    import sys

    rss_mb = 0.0
    try:
        import psutil

        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        pass
    vram_mb = 0.0
    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                vram_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        except Exception:
            pass
    return {
        "rss_mb": rss_mb,
        "vram_allocated_mb": vram_mb,
        "uploads_mb": _dir_size_mb(UPLOADS_DIR),
        "cache_mb": _dir_size_mb(CACHE_DIR),
        "outputs_mb": _dir_size_mb(OUTPUTS_DIR),
        "active_jobs": len(_jobs),
    }


@app.post("/api/system/cleanup")
def cleanup_temp_uploads() -> Dict[str, Any]:
    """Safely clear temporary uploaded copies and trigger Python/CUDA garbage collection."""
    removed = 0
    freed_bytes = 0
    if UPLOADS_DIR.exists():
        for f in UPLOADS_DIR.iterdir():
            if f.is_file() and _is_within_allowed_roots(f):
                try:
                    sz = f.stat().st_size
                    f.unlink()
                    removed += 1
                    freed_bytes += sz
                except OSError:
                    pass
    _compute_waveform_peaks.cache_clear()
    _release_runtime_memory()
    return {
        "removed_files": removed,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


@app.post("/api/system/shutdown")
def graceful_shutdown() -> Dict[str, str]:
    """Gracefully terminate the desktop-managed backend process (token-protected when in desktop mode)."""
    def _stop_soon() -> None:
        time.sleep(0.25)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_stop_soon, daemon=True).start()
    return {"status": "shutting_down"}


FAVORITES_FILE = DATA_DIR / "user_favorites.json"
_favs_lock = threading.Lock()

# Bilingual band/artist alias map so users can search in Chinese, Japanese, or English
_ARTIST_ALIAS_RULES: List[tuple[tuple[str, ...], str, str]] = [
    (("ヨルシカ", "yorushika", "希区柯克", "hitchcock", "櫂"), "ヨルシカ (Yorushika)", "ヨルシカ yorushika 夜鹿 n-buna 日摇"),
    (("結束バンド", "bocchi", "星座になれたら", "孤独摇滚"), "結束バンド (孤独摇滚)", "結束バンド 孤独摇滚 bocchi the rock kessoku band 后藤一里"),
    (("alexandros", "閃光", "白井"), "[Alexandros]", "alexandros 閃光 闪光 高达 日摇"),
    (("beyond", "海阔天空"), "Beyond", "beyond 黄贯中 黄家驹 港乐 经典摇滚"),
    (("sweet child", "guns", "slash"), "Guns N' Roses (Slash)", "guns n roses 枪花 slash sweet child o mine 硬摇滚"),
    (("get lucky", "martin miller"), "Daft Punk / Martin Miller", "daft punk nile rodgers martin miller funk citypop"),
    (("john mayer", "slow dancing"), "John Mayer", "john mayer 约翰梅尔 布鲁斯 blues slow dancing"),
    (("toshiki", "soejima", "life is better"), "Toshiki Soejima", "toshiki soejima 副岛俊树 neo soul neosoul 布鲁斯"),
    (("ac⧸dc", "ac/dc", "back in black"), "AC/DC", "acdc ac/dc back in black angus young 经典摇滚"),
    (("nirvana", "smells like teen spirit"), "Nirvana", "nirvana 涅槃 kurt cobain grunge 朋克"),
    (("linkin park", "numb"), "Linkin Park", "linkin park 林肯公园 numb 新金属 现代金属"),
    (("metallica", "master of puppets"), "Metallica", "metallica 金属乐队 激流金属 master of puppets"),
    (("kurayamisaka", "ハイウェイ", "盯鞋"), "kurayamisaka", "kurayamisaka 盯鞋 shoegaze 后摇 氛围"),
    (("toe-", "メトロノーム", "节拍器"), "toe", "toe 数学摇滚 math rock 后摇 post rock 节拍器"),
    (("晴天",), "周杰伦", "周杰伦 jay chou 晴天 华语流行"),
    (("温柔", "五月天"), "五月天 (Mayday)", "五月天 mayday 温柔 华语流行 摇滚"),
    (("funk",), "Funk 律动", "funk 切音 律动 city pop"),
]


def _infer_artist_and_aliases(title: str) -> tuple[str, str]:
    low = title.lower()
    for keys, artist_label, aliases in _ARTIST_ALIAS_RULES:
        if any(k.lower() in low for k in keys):
            return artist_label, aliases
    return "吉他翻弹 / 曲库", ""


def _load_favorites() -> List[str]:
    with _favs_lock:
        if not FAVORITES_FILE.exists():
            return []
        try:
            raw = json.loads(FAVORITES_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [str(x) for x in raw if isinstance(x, str)]
        except Exception:
            pass
        return []


def _save_favorites(favs: List[str]) -> None:
    with _favs_lock:
        FAVORITES_FILE.parent.mkdir(parents=True, exist_ok=True)
        FAVORITES_FILE.write_text(
            json.dumps(sorted(set(favs)), indent=2, ensure_ascii=False), encoding="utf-8"
        )


class FavoriteToggleRequest(BaseModel):
    result_id: str


@app.get("/api/favorites")
def get_favorites() -> Dict[str, Any]:
    return {"favorites": _load_favorites()}


@app.post("/api/favorites/toggle")
def toggle_favorite(req: FavoriteToggleRequest) -> Dict[str, Any]:
    """Toggle a song in the persistent favorites collection (strictly sandbox-validated result_id)."""
    out_dir = _safe_output_dir(req.result_id)
    if not (out_dir / "analysis_result.json").exists():
        raise HTTPException(status_code=404, detail="曲目不存在，无法收藏")

    favs = _load_favorites()
    if req.result_id in favs:
        favs = [x for x in favs if x != req.result_id]
        is_fav = False
    else:
        favs.append(req.result_id)
        is_fav = True
    _save_favorites(favs)
    return {"result_id": req.result_id, "is_favorite": is_fav, "favorites": sorted(set(favs))}


@app.get("/api/library")
def list_library(q: Optional[str] = Query(None, max_length=120)) -> Dict[str, Any]:
    """List analyzed songs (with favorites + bilingual song/band search) + style catalog + local files."""
    fav_set = set(_load_favorites())
    query_tokens = [tok.strip().lower() for tok in (q or "").split() if tok.strip()]

    analyzed: List[Dict[str, Any]] = []
    if OUTPUTS_DIR.exists():
        for analysis_file in OUTPUTS_DIR.rglob("analysis_result.json"):
            rel_dir = analysis_file.parent.relative_to(OUTPUTS_DIR)
            result_id = str(rel_dir).replace("\\", "/")
            if "synthetic_3section_demo" in result_id:
                continue
            try:
                data = json.loads(analysis_file.read_text(encoding="utf-8"))
                style_id, style_name = _infer_style_from_result_id(result_id, data)
                title = Path(data["source_file"]).stem
                artist_name, aliases = _infer_artist_and_aliases(title)
                tab_file = analysis_file.parent / "tab_timeline.json"
                tab_pages = 0
                tab_thumb_url = None
                if tab_file.exists():
                    td = json.loads(tab_file.read_text(encoding="utf-8"))
                    pages = td.get("pages", [])
                    tab_pages = len(pages)
                    if pages:
                        sample_page = pages[min(1, len(pages) - 1)]
                        if Path(sample_page["image_path"]).exists():
                            tab_thumb_url = _media_url(sample_page["image_path"])

                segs = data.get("segments", [])
                primary_tone = segs[0]["matched_anchor_name"] if segs else ""
                is_curated_8 = result_id.startswith("eight_styles/")
                search_blob = f"{title} {artist_name} {aliases} {style_name} {primary_tone}".lower()
                if query_tokens and not all(tok in search_blob for tok in query_tokens):
                    continue

                analyzed.append(
                    {
                        "result_id": result_id,
                        "title": title,
                        "artist_name": artist_name,
                        "search_aliases": aliases,
                        "style_id": style_id,
                        "style_name": style_name,
                        "duration_sec": data.get("duration_sec", 0),
                        "bpm": data.get("bpm", 0),
                        "key_hint": data.get("key_hint", ""),
                        "segment_count": len(segs),
                        "primary_tone": primary_tone,
                        "tab_page_count": tab_pages,
                        "tab_thumb_url": tab_thumb_url,
                        "is_curated_8": is_curated_8,
                        "is_favorite": result_id in fav_set,
                    }
                )
            except Exception:
                continue

    analyzed.sort(
        key=lambda x: (
            0 if x["is_favorite"] else 1,
            0 if x["tab_page_count"] >= 6 else (1 if x["tab_page_count"] > 0 else 2),
            0 if x["is_curated_8"] else 1,
            x["style_id"],
            -x["tab_page_count"],
            x["title"],
        )
    )

    styles_catalog = [
        {"style_id": k, "name_zh": str(v["name_zh"]), "short_zh": str(v["short_zh"])}
        for k, v in STYLE_META.items()
    ]

    local_files: List[Dict[str, Any]] = []
    if TEST_DIR.exists():
        for ext in ("*.mp4", "*.mp3", "*.wav", "*.m4a"):
            for f in sorted(TEST_DIR.rglob(ext)):
                local_files.append(
                    {
                        "name": f.name,
                        "stem": f.stem,
                        "path": str(f.resolve()),
                        "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                    }
                )

    return {
        "styles": styles_catalog,
        "analyzed": analyzed,
        "local_files": local_files[:60],
    }


@app.get("/api/separation/modes")
def get_separation_modes() -> Dict[str, Any]:
    """Return available local guitar separation engines and offline readiness."""
    return {"modes": available_separation_modes(), "default": "roformer_cascade"}


@app.post("/api/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    pickup: str = Form("SSS"),
    gear_type: str = Form("entry_multi_fx"),
    gear_model_hint: Optional[str] = Form(None),
    extract_tabs: bool = Form(True),
    separation_mode: SeparationMode = Form("roformer_cascade"),
) -> Dict[str, Any]:
    safe_name = _sanitize_upload_filename(file.filename)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = (UPLOADS_DIR / safe_name).resolve(strict=False)
    if not dest.is_relative_to(UPLOADS_DIR.resolve()):
        raise HTTPException(status_code=400, detail="非法上传文件名")

    # Stream in 1MB chunks with strict size cap to prevent memory/disk DoS
    total_bytes = 0
    try:
        with dest.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    out_f.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="文件超过 500 MB 安全大小限制")
                out_f.write(chunk)
    finally:
        await file.close()

    gear = GearProfile(
        guitar_pickup_config=pickup,  # type: ignore
        gear_type=gear_type,  # type: ignore
        gear_model_hint=gear_model_hint or None,
    )
    job_id = uuid.uuid4().hex[:10]
    result_id = dest.stem
    with _jobs_lock:
        _evict_old_jobs_locked()
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 5,
            "message": f"已接收 {safe_name}，排队进入解析引擎...",
            "result_id": None,
            "error": None,
        }
    _executor.submit(_run_analysis_job, job_id, dest, gear, extract_tabs, result_id, separation_mode, False)
    return {"job_id": job_id, "result_id": result_id}


class LocalAnalyzeRequest(BaseModel):
    file_path: str
    pickup: str = "SSS"
    gear_type: str = "entry_multi_fx"
    gear_model_hint: Optional[str] = None
    extract_tabs: bool = True
    separation_mode: SeparationMode = "roformer_cascade"


class ReseparateRequest(BaseModel):
    separation_mode: SeparationMode = "roformer_cascade"


@app.post("/api/analyze/local")
def analyze_local(req: LocalAnalyzeRequest) -> Dict[str, Any]:
    if _has_unsafe_path_syntax(req.file_path):
        raise HTTPException(status_code=400, detail="文件路径包含非法字符")
    target = Path(req.file_path)
    if not target.exists() or not target.is_file() or not _is_within_allowed_roots(target, req.file_path):
        raise HTTPException(status_code=403, detail="文件路径无效或不在允许的素材沙箱目录内")
    if target.suffix.lower() not in ALLOWED_AUDIO_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="仅允许解析音频或视频文件")
    if target.stat().st_size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="本地文件超过 500 MB 安全大小限制")

    gear = GearProfile(
        guitar_pickup_config=req.pickup,  # type: ignore
        gear_type=req.gear_type,  # type: ignore
        gear_model_hint=req.gear_model_hint or None,
    )
    job_id = uuid.uuid4().hex[:10]
    safe_stem = Path(_sanitize_upload_filename(target.name)).stem
    with _jobs_lock:
        _evict_old_jobs_locked()
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 5,
            "message": f"准备解析本地文件 {target.name}...",
            "result_id": None,
            "error": None,
        }
    _executor.submit(_run_analysis_job, job_id, target, gear, req.extract_tabs, safe_stem, req.separation_mode, False)
    return {"job_id": job_id, "result_id": safe_stem}


def _run_reseparate_job(job_id: str, result_id: str, separation_mode: SeparationMode) -> None:
    """Re-separate an existing library song using a higher-accuracy RoFormer engine without losing its TABs."""
    result = None
    diag = None
    try:
        out_dir = _safe_output_dir(result_id)
        analysis_path = out_dir / "analysis_result.json"
        if not analysis_path.exists():
            raise FileNotFoundError(f"未找到分析结果: {result_id}")

        raw_existing = json.loads(analysis_path.read_text(encoding="utf-8"))
        file_hash = str(raw_existing["file_hash"])
        orig_source_str = str(raw_existing["source_file"])
        gear = GearProfile(**raw_existing["gear_profile"])
        cache_dir = CACHE_DIR / file_hash
        decoded_wav = cache_dir / "decoded.wav"

        # Prefer original source file if inside sandbox; otherwise use cached decoded.wav directly
        source_cand = Path(orig_source_str)
        if source_cand.exists() and _is_within_allowed_roots(source_cand, orig_source_str):
            input_for_sep = source_cand
            preserve_hash = False
        elif decoded_wav.exists():
            input_for_sep = decoded_wav
            preserve_hash = True
        else:
            raise FileNotFoundError("找不到该曲目的原始音频或缓存 decoded.wav，无法重新分离")

        mode_name = MODE_LABELS.get(separation_mode, separation_mode)
        _update_job(
            job_id,
            status="separating",
            progress=22,
            message=f"正在用 {mode_name} 重新分离吉他轨（高潮人声段增强）...",
        )

        if not preserve_hash:
            result, diag = analyze_song(
                input_path=input_for_sep,
                gear_profile=gear,
                data_dir=DATA_DIR,
                skip_separation=False,
                force_separate=True,
                separation_mode=separation_mode,
            )
        else:
            # Separate directly in existing cache_dir so file_hash & media cache stay unified!
            from app.audio.separator import separate_guitar_stem
            from app.audio.music_meta import classify_playing_texture, extract_bpm_and_key
            from app.audio.segmenter import segment_guitar_track
            from app.audio.features import compute_frame_observability_curves, extract_segment_dsp_features
            from app.tone_db.synthetic_bank import SyntheticToneBank
            from app.schemas.tone import SegmentAnalysis
            from app.pipeline import DiagnosticContext

            sep_info = separate_guitar_stem(
                decoded_wav,
                cache_dir=cache_dir,
                separation_mode=separation_mode,
                force=True,
            )
            mix_np, sr_mix = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
            mix_mono = np.mean(mix_np, axis=1)
            gtr_np, sr = sf.read(str(sep_info.guitar_wav), dtype="float32", always_2d=True)
            gtr_stereo = gtr_np.T
            gtr_mono = np.mean(gtr_stereo, axis=0)
            bpm, beat_times, key_hint = extract_bpm_and_key(mix_mono, sr_mix)
            seg_result = segment_guitar_track(gtr_mono, sr=sr, beat_times=beat_times, min_segment_sec=5.0, max_segments=10)
            is_roformer = separation_mode in ("roformer_cascade", "bs_roformer_sw")
            bank_fn = "synthetic_bank_roformer_v2.json" if is_roformer else "synthetic_bank_demucs_v2.json"
            tone_bank = SyntheticToneBank(
                cache_path=DATA_DIR / "tone_bank" / bank_fn,
                demucs_calibrate=True,
                calibration_mode="bs_roformer_sw" if is_roformer else "htdemucs_6s",
            )
            raw_feats = []
            for s_sec, e_sec in seg_result.boundaries_sec:
                s_i, e_i = int(s_sec * sr), min(gtr_stereo.shape[1], int(e_sec * sr))
                if e_i - s_i < int(sr * 1.5):
                    continue
                clip = gtr_stereo[:, s_i:e_i]
                raw_feats.append((s_sec, e_sec, clip, extract_segment_dsp_features(clip, sr, bpm=bpm)))
            if raw_feats:
                mid_vals = [f.mid_hump_ratio_db for _, _, _, f in raw_feats]
                gain_vals = [f.gain_score for _, _, _, f in raw_feats]
                min_mid, min_gain = float(min(mid_vals)), float(min(gain_vals))
                for _, _, _, f in raw_feats:
                    f.within_song_mid_jump_db = round(f.mid_hump_ratio_db - min_mid, 2)
                    f.within_song_gain_jump = round(f.gain_score - min_gain, 2)
            segments = []
            anchor_ltas: Dict[str, Dict[str, float]] = {}
            for idx_s, (s_sec, e_sec, clip, feat) in enumerate(raw_feats, start=1):
                arch, score, recipe = tone_bank.match_and_refine(feat)
                anchor_ltas[arch.anchor_id] = tone_bank.fingerprints[arch.anchor_id].ltas_bands_db
                advice = translate_recipe_to_gear(recipe, gear)
                segments.append(
                    SegmentAnalysis(
                        segment_id=f"S{idx_s}",
                        start_sec=round(s_sec, 2),
                        end_sec=round(e_sec, 2),
                        label_zh=f"段落 {idx_s} · {arch.name_zh}",
                        playing_texture=classify_playing_texture(np.mean(clip, axis=0), sr),
                        matched_anchor_id=arch.anchor_id,
                        matched_anchor_name=arch.name_zh,
                        match_score=score,
                        style_tags=arch.style_tags,
                        dsp_features=feat,
                        signal_chain=recipe,
                        gear_advice=advice,
                    )
                )
            result = SongAnalysisResult(
                source_file=orig_source_str,
                file_hash=file_hash,
                duration_sec=round(len(gtr_mono) / sr, 2),
                sample_rate=sr,
                bpm=bpm,
                key_hint=key_hint,
                guitar_stem_path=str(sep_info.guitar_wav),
                backing_stem_path=str(sep_info.backing_no_guitar_wav),
                gear_profile=gear,
                segments=segments,
            )
            diag = DiagnosticContext(
                guitar_mono=gtr_mono,
                sample_rate=sr,
                seg_result=seg_result,
                curves=compute_frame_observability_curves(gtr_mono, sr),
                separation_info=sep_info,
                anchor_ltas=anchor_ltas,
            )

        _update_job(job_id, status="analyzing", progress=80, message="正在基于新吉他轨重新生成音色建议与诊断图...")
        (out_dir / "analysis_result.json").write_text(
            json.dumps(result.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_diagnostic_plot(result, diag, out_dir / "diagnostic_plot.png")
        _update_job(job_id, status="done", progress=100, message=f"已切换至 {mode_name} 并完成重分析！", result_id=result_id)
    except Exception as exc:
        _update_job(job_id, status="error", progress=100, message=f"重新分离失败: {exc}", error=str(exc))
    finally:
        del result, diag
        _release_runtime_memory()


@app.post("/api/results/{result_id:path}/reseparate")
def reseparate_result(result_id: str, req: ReseparateRequest) -> Dict[str, Any]:
    """Re-separate an existing analyzed song with BS-RoFormer-SW or Two-Stage Cascade."""
    out_dir = _safe_output_dir(result_id)
    if not (out_dir / "analysis_result.json").exists():
        raise HTTPException(status_code=404, detail="未找到分析结果")

    job_id = uuid.uuid4().hex[:10]
    mode_name = MODE_LABELS.get(req.separation_mode, req.separation_mode)
    with _jobs_lock:
        _evict_old_jobs_locked()
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 5,
            "message": f"排队使用 {mode_name} 重新分离...",
            "result_id": result_id,
            "error": None,
        }
    _executor.submit(_run_reseparate_job, job_id, result_id, req.separation_mode)
    return {"job_id": job_id, "result_id": result_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


@app.get("/api/results/{result_id:path}")
def get_result(result_id: str) -> Dict[str, Any]:
    return _load_result_payload(result_id)


@app.post("/api/results/{result_id:path}/retranslate")
def retranslate_result_gear(result_id: str, gear: GearProfile) -> Dict[str, Any]:
    """Instantaneously re-translate all segments to a new user guitar/amp gear profile without re-running audio AI."""
    out_dir = _safe_output_dir(result_id)
    analysis_path = out_dir / "analysis_result.json"
    if not analysis_path.exists():
        raise HTTPException(status_code=404, detail="未找到分析结果")

    raw_existing = json.loads(analysis_path.read_text(encoding="utf-8"))
    model = SongAnalysisResult(**raw_existing)
    model.gear_profile = gear
    for seg in model.segments:
        seg.gear_advice = translate_recipe_to_gear(seg.signal_chain, gear)

    updated_dict = model.model_dump()
    if "genre_style_id" in raw_existing:
        updated_dict["genre_style_id"] = raw_existing["genre_style_id"]
    if "genre_style_name" in raw_existing:
        updated_dict["genre_style_name"] = raw_existing["genre_style_name"]

    analysis_path.write_text(
        json.dumps(updated_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return _load_result_payload(result_id)


@app.post("/api/preview/tone")
def preview_tone(req: TonePreviewRequest) -> Response:
    """Real-time virtual pedalboard knob previewer: returns WAV audio bytes."""
    song_guitar_path: Optional[Path] = None
    if req.riff_style == "song_guitar" and req.result_id:
        out_dir = _safe_output_dir(req.result_id)
        analysis_file = out_dir / "analysis_result.json"
        if analysis_file.exists():
            try:
                data = json.loads(analysis_file.read_text(encoding="utf-8"))
                raw_g = data.get("guitar_stem_path")
                if raw_g:
                    cand = Path(raw_g)
                    if cand.exists() and _is_within_allowed_roots(cand, str(raw_g)):
                        song_guitar_path = cand
            except Exception:
                song_guitar_path = None
    wav_bytes = render_preview_wav_bytes(req, song_guitar_path=song_guitar_path)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/api/media/file")
def serve_media_file(path: str = Query(...)) -> FileResponse:
    if _has_unsafe_path_syntax(path):
        raise HTTPException(status_code=403, detail="非法的媒体路径")
    target = Path(path)
    if not _is_within_allowed_roots(target, path):
        raise HTTPException(status_code=403, detail="禁止访问沙箱目录之外的文件")
    if target.suffix.lower() not in ALLOWED_SERVE_EXTS:
        raise HTTPException(status_code=403, detail="禁止读取非媒体/图片文件")
    resolved = target.resolve(strict=False)
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="媒体文件不存在")
    return FileResponse(str(resolved))


@app.get("/api/vlm/hardware")
def get_vlm_hardware_plan() -> Dict[str, Any]:
    """Report auto-detected local GPU/RAM hardware plan for local VLM TAB-to-GP5 recognition."""
    from dataclasses import asdict
    from app.video.tab_to_gp5 import detect_vlm_hardware_plan

    return asdict(detect_vlm_hardware_plan())


@app.get("/api/results/{result_id:path}/stems/{stem_id}/download")
def download_single_stem(result_id: str, stem_id: str) -> FileResponse:
    """Download an individual separated stem WAV (vocals, drums, bass, guitar, piano, other, or backing)."""
    if stem_id not in set(ALL_STEM_IDS) | {"backing"}:
        raise HTTPException(status_code=400, detail=f"不支持的音轨类型: {stem_id}")
    out_dir = _safe_output_dir(result_id)
    analysis_path = out_dir / "analysis_result.json"
    if not analysis_path.exists():
        raise HTTPException(status_code=404, detail="未找到分析结果")
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    cache_dir = CACHE_DIR / analysis["file_hash"]
    if stem_id == "backing":
        target = Path(analysis["backing_stem_path"])
    else:
        cand = cache_dir / "stems" / f"{stem_id}.wav"
        target = cand if cand.exists() else (Path(analysis["guitar_stem_path"]) if stem_id == "guitar" else cand)
    if not target.exists() or not _is_within_allowed_roots(target):
        raise HTTPException(status_code=404, detail=f"未找到音轨 {stem_id}，请先执行 6 轨高精分离")
    stem_label = STEM_LABELS_ZH.get(stem_id, stem_id)
    song_stem = Path(analysis["source_file"]).stem[:50]
    safe_dl_name = f"{song_stem}_{stem_label}.wav"
    return FileResponse(str(target), media_type="audio/wav", filename=safe_dl_name)


@app.get("/api/results/{result_id:path}/export/pdf")
def export_result_pdf(result_id: str, force: bool = Query(False)) -> FileResponse:
    """Export clean denoised A4 printable guitar TAB PDF with ToneCraft tone-change annotations."""
    from app.video.tab_pdf_exporter import export_tab_pdf

    out_dir = _safe_output_dir(result_id)
    try:
        pdf_path = export_tab_pdf(out_dir, force=force)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    dl_name = f"{out_dir.name[:40]}_ToneCraft.pdf"
    return FileResponse(str(pdf_path), media_type="application/pdf", filename=dl_name)


class GP5ExportRequest(BaseModel):
    max_pages: Optional[int] = None
    force: bool = False


class AudioTabRequest(BaseModel):
    force: bool = False


@app.post("/api/results/{result_id:path}/export/gp5")
def generate_result_gp5(result_id: str, req: GP5ExportRequest) -> Dict[str, Any]:
    """Run local Qwen2.5-VL-3B-Instruct (4-bit NF4 on GPU) to convert synced TAB pages into .gp5."""
    from app.video.tab_to_gp5 import export_tab_to_gp5

    out_dir = _safe_output_dir(result_id)
    clamped_pages = None if req.max_pages is None or req.max_pages <= 0 else max(1, min(120, int(req.max_pages)))
    try:
        # Execute on the single-worker GPU executor so separation and VLM never contend for VRAM
        future = _executor.submit(export_tab_to_gp5, out_dir, clamped_pages, force=req.force)
        summary = future.result()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    summary["download_url"] = f"/api/results/{quote(result_id, safe='/')}/download/gp5"
    return summary


def _run_gp5_export_job(
    job_id: str,
    result_id: str,
    out_dir: Path,
    max_pages: Optional[int],
    force: bool,
) -> None:
    from app.video.tab_to_gp5 import export_tab_to_gp5

    def _on_progress(done_pages: int, total_pages: int, msg: str) -> None:
        pct = 12 if total_pages <= 0 else min(98, 12 + int(round((done_pages / total_pages) * 85)))
        _update_job(job_id, status="extracting_tabs", progress=pct, message=msg)

    try:
        _update_job(job_id, status="extracting_tabs", progress=8, message="正在加载本地 Qwen2.5-VL-3B 视觉模型...")
        summary = export_tab_to_gp5(
            out_dir,
            max_pages=max_pages,
            force=force,
            progress_cb=_on_progress,
        )
        _update_job(
            job_id,
            status="done",
            progress=100,
            message=(
                f"全曲 GP5 导出完成：{summary.get('pages_processed', 0)}/{summary.get('total_pages_in_song', 0)} 页 · "
                f"{summary.get('measures_exported', 0)} 小节 · 识别 {summary.get('notes_recognized', 0)} 音符"
            ),
            result_id=result_id,
        )
    except Exception as exc:
        _update_job(job_id, status="error", progress=100, message=f"GP5 导出失败: {exc}", error=str(exc))
    finally:
        _release_runtime_memory()


@app.post("/api/results/{result_id:path}/export/gp5/async")
def start_async_gp5_export(result_id: str, req: GP5ExportRequest) -> Dict[str, Any]:
    """Start background GPU job to convert ALL TAB pages of a song into .gp5 with live progress polling."""
    out_dir = _safe_output_dir(result_id)
    if not (out_dir / "tab_timeline.json").exists():
        raise HTTPException(status_code=404, detail="该曲目未检出视频六线谱，请使用纯音频扒谱功能")
    clamped_pages = None if req.max_pages is None or req.max_pages <= 0 else max(1, min(120, int(req.max_pages)))
    job_id = uuid.uuid4().hex[:10]
    with _jobs_lock:
        _evict_old_jobs_locked()
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 5,
            "message": "已排队等待本地 Qwen2.5-VL 视觉识别整曲六线谱...",
            "result_id": result_id,
            "error": None,
        }
    _executor.submit(_run_gp5_export_job, job_id, result_id, out_dir, clamped_pages, req.force)
    return {
        "job_id": job_id,
        "result_id": result_id,
        "download_url": f"/api/results/{quote(result_id, safe='/')}/download/gp5",
    }


@app.get("/api/results/{result_id:path}/download/gp5")
def download_result_gp5(result_id: str) -> FileResponse:
    """Download the generated Guitar Pro 5 (.gp5) file for an analyzed song."""
    out_dir = _safe_output_dir(result_id)
    gp5_path = out_dir / "guitar_tab.gp5"
    if not gp5_path.exists():
        raise HTTPException(status_code=404, detail="尚未生成 GP5 乐谱，请先点击导出 GP5")
    dl_name = f"{out_dir.name[:40]}_ToneCraft.gp5"
    return FileResponse(str(gp5_path), media_type="application/octet-stream", filename=dl_name)


@app.get("/api/results/{result_id:path}/audio-tab")
def get_cached_audio_tab(result_id: str) -> Dict[str, Any]:
    """Return cached pure-audio guitar transcription preview if already generated."""
    out_dir = _safe_output_dir(result_id)
    preview_path = out_dir / "audio_tab_preview.json"
    if not preview_path.exists():
        return {"available": False, "preview": None}
    preview = json.loads(preview_path.read_text(encoding="utf-8"))
    preview["gp5_download_url"] = f"/api/results/{quote(result_id, safe='/')}/download/audio-tab/gp5"
    return {"available": True, "preview": preview}


@app.post("/api/results/{result_id:path}/audio-tab")
def generate_audio_tab(result_id: str, req: AudioTabRequest) -> Dict[str, Any]:
    """Transcribe an isolated guitar audio stem (pure MP3/WAV) into playable 6-string TAB + .gp5."""
    from app.audio.audio_to_tab import transcribe_guitar_audio_to_tab

    out_dir = _safe_output_dir(result_id)
    try:
        transcribe_guitar_audio_to_tab(out_dir, force=req.force)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    preview_path = out_dir / "audio_tab_preview.json"
    preview = json.loads(preview_path.read_text(encoding="utf-8"))
    preview["gp5_download_url"] = f"/api/results/{quote(result_id, safe='/')}/download/audio-tab/gp5"
    return {"available": True, "preview": preview}


@app.get("/api/results/{result_id:path}/download/audio-tab/gp5")
def download_audio_tab_gp5(result_id: str) -> FileResponse:
    """Download the pure-audio-transcribed Guitar Pro 5 (.gp5) file."""
    out_dir = _safe_output_dir(result_id)
    gp5_path = out_dir / "audio_tab.gp5"
    if not gp5_path.exists():
        raise HTTPException(status_code=404, detail="尚未执行纯音频扒谱，请先点击 AI 音频扒谱")
    dl_name = f"{out_dir.name[:40]}_AudioTab.gp5"
    return FileResponse(str(gp5_path), media_type="application/octet-stream", filename=dl_name)
