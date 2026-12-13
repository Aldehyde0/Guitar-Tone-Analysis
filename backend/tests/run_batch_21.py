from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import imageio_ffmpeg
import yt_dlp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(r"f:\guitar")
BACKEND_ROOT = REPO_ROOT / "backend"
VENV_PYTHON = BACKEND_ROOT / ".venv" / "Scripts" / "python.exe"
ANALYZE_CLI = BACKEND_ROOT / "analyze_cli.py"
EXTRACT_TABS_CLI = BACKEND_ROOT / "extract_tabs_cli.py"

VIDEO_URL = "https://www.bilibili.com/video/BV1rdPJznExJ/"
DOWNLOAD_DIR = REPO_ROOT / "test" / "BV1rdPJznExJ"
OUTPUT_ROOT = BACKEND_ROOT / "data" / "outputs" / "BV1rdPJznExJ"
BATCH_RESULTS_JSON = OUTPUT_ROOT / "batch_results.json"
MANIFEST_JSON = DOWNLOAD_DIR / "manifest.json"


def sanitize_filename(name: str, max_len: int = 72) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .")
    return cleaned or "untitled"


def download_all(url: str = VIDEO_URL, download_dir: Path = DOWNLOAD_DIR) -> None:
    download_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"[download] Using ffmpeg: {ffmpeg_exe}", flush=True)
    print(f"[download] Inspecting URL: {url}", flush=True)

    probe_opts = {
        "noplaylist": False,
        "quiet": True,
        "no_warnings": False,
        "extract_flat": "in_playlist",
    }
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    entries: List[Dict[str, Any]] = []
    if info and info.get("_type") == "playlist" and info.get("entries"):
        raw_entries = list(info["entries"])
        print(
            f"[download] Detected playlist/multi-P: '{info.get('title')}' with {len(raw_entries)} entries",
            flush=True,
        )
        for idx, entry in enumerate(raw_entries, start=1):
            if not entry:
                continue
            entries.append(
                {
                    "index": idx,
                    "id": entry.get("id"),
                    "title": entry.get("title") or f"part_{idx:02d}",
                    "url": entry.get("webpage_url") or entry.get("url") or url,
                    "duration": entry.get("duration"),
                    "playlist_index": idx,
                }
            )
    elif info:
        print(
            f"[download] Detected single video: '{info.get('title')}' (entries not found)",
            flush=True,
        )
        entries.append(
            {
                "index": 1,
                "id": info.get("id"),
                "title": info.get("title") or "video_01",
                "url": info.get("webpage_url") or url,
                "duration": info.get("duration"),
                "playlist_index": 1,
            }
        )
    else:
        raise RuntimeError(f"Failed to extract metadata from {url}")

    manifest_items: List[Dict[str, Any]] = []
    total = len(entries)
    for item in entries:
        idx = item["index"]
        raw_title = item["title"]
        safe_title = sanitize_filename(raw_title)
        prefix = f"{idx:02d}_{safe_title}"
        target_mp4 = download_dir / f"{prefix}.mp4"

        if target_mp4.exists() and target_mp4.stat().st_size > 100_000:
            print(
                f"[download] [{idx:02d}/{total:02d}] Already exists, skipping: {target_mp4.name}",
                flush=True,
            )
            item["file_path"] = str(target_mp4)
            item["status"] = "skipped_existing"
            manifest_items.append(item)
            continue

        print(
            f"[download] [{idx:02d}/{total:02d}] Downloading: {raw_title} -> {target_mp4.name}",
            flush=True,
        )
        t0 = time.perf_counter()
        dl_opts = {
            "noplaylist": False,
            "playlist_items": str(idx),
            "ffmpeg_location": ffmpeg_exe,
            "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": str(download_dir / f"{prefix}.%(ext)s"),
            "quiet": False,
            "no_warnings": False,
            "retries": 5,
            "fragment_retries": 5,
            "socket_timeout": 30,
        }
        try:
            # Prefer downloading via parent playlist URL + playlist_items so Bilibili multi-P works reliably
            target_url = url if total > 1 else item["url"]
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([target_url])
            elapsed = round(time.perf_counter() - t0, 2)
            if target_mp4.exists() and target_mp4.stat().st_size > 0:
                item["file_path"] = str(target_mp4)
                item["size_bytes"] = target_mp4.stat().st_size
                item["download_sec"] = elapsed
                item["status"] = "ok"
                print(
                    f"[download] [{idx:02d}/{total:02d}] Done ({elapsed:.1f}s, {item['size_bytes']/1e6:.1f} MB)",
                    flush=True,
                )
            else:
                # Check if another extension was created
                candidates = list(download_dir.glob(f"{prefix}.*"))
                item["status"] = "missing_mp4"
                item["candidates"] = [str(c) for c in candidates]
                print(
                    f"[download] [{idx:02d}/{total:02d}] WARNING: MP4 not found; candidates={candidates}",
                    flush=True,
                )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            item["status"] = "error"
            item["error"] = f"{type(exc).__name__}: {exc}"
            item["download_sec"] = elapsed
            print(
                f"[download] [{idx:02d}/{total:02d}] ERROR ({elapsed:.1f}s): {item['error']}",
                flush=True,
            )
        manifest_items.append(item)
        MANIFEST_JSON.write_text(
            json.dumps(
                {
                    "source_url": url,
                    "playlist_title": info.get("title"),
                    "total_entries": total,
                    "items": manifest_items,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    ok_cnt = sum(1 for x in manifest_items if x.get("status") in ("ok", "skipped_existing"))
    print(f"[download] Finished: {ok_cnt}/{total} videos ready in {download_dir}", flush=True)


def _run_subprocess(cmd: List[str], timeout_sec: int = 900) -> Dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(BACKEND_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "returncode": proc.returncode,
            "elapsed_sec": elapsed,
            "stdout_tail": proc.stdout[-2000:] if proc.stdout else "",
            "stderr_tail": proc.stderr[-2000:] if proc.stderr else "",
            "error": None if proc.returncode == 0 else f"exit_code={proc.returncode}",
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "returncode": -1,
            "elapsed_sec": elapsed,
            "stdout_tail": (exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-2000:] if isinstance(exc.stderr, str) else "",
            "error": f"TimeoutExpired after {timeout_sec}s",
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "returncode": -2,
            "elapsed_sec": elapsed,
            "stdout_tail": "",
            "stderr_tail": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_batch(
    download_dir: Path = DOWNLOAD_DIR,
    output_root: Path = OUTPUT_ROOT,
    resume: bool = False,
    start_index: int = 1,
    end_index: Optional[int] = None,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    mp4_files = sorted(download_dir.glob("*.mp4"))
    if not mp4_files:
        raise RuntimeError(f"No MP4 files found in {download_dir}")

    existing_by_stem: Dict[str, Dict[str, Any]] = {}
    if BATCH_RESULTS_JSON.exists():
        try:
            prev = json.loads(BATCH_RESULTS_JSON.read_text(encoding="utf-8"))
            for row in prev.get("songs", []):
                existing_by_stem[row["stem"]] = row
        except Exception:
            pass

    songs_results: List[Dict[str, Any]] = []
    batch_t0 = time.perf_counter()
    total = len(mp4_files)
    print(f"[batch] Found {total} MP4 files in {download_dir}", flush=True)

    for idx, mp4 in enumerate(mp4_files, start=1):
        stem = mp4.stem
        out_dir = output_root / stem
        out_dir.mkdir(parents=True, exist_ok=True)

        if idx < start_index or (end_index is not None and idx > end_index):
            if stem in existing_by_stem:
                songs_results.append(existing_by_stem[stem])
            continue

        if (
            resume
            and stem in existing_by_stem
            and existing_by_stem[stem].get("analyze", {}).get("returncode") == 0
            and existing_by_stem[stem].get("tabs", {}).get("returncode") == 0
            and (out_dir / "analysis_result.json").exists()
        ):
            print(f"[batch] [{idx:02d}/{total:02d}] Resume-skipping completed: {mp4.name}", flush=True)
            songs_results.append(existing_by_stem[stem])
            continue

        print(f"\n[batch] [{idx:02d}/{total:02d}] Processing: {mp4.name}", flush=True)

        analyze_cmd = [
            str(VENV_PYTHON),
            str(ANALYZE_CLI),
            str(mp4),
            "--pickup",
            "HSS",
            "--gear",
            "entry_multi_fx",
            "--gear-model",
            "NUX MG-300",
            "--output-dir",
            str(out_dir),
        ]
        print(f"  -> Running analyze_cli.py ...", flush=True)
        analyze_res = _run_subprocess(analyze_cmd, timeout_sec=900)
        print(
            f"  <- analyze_cli.py rc={analyze_res['returncode']} ({analyze_res['elapsed_sec']:.1f}s)",
            flush=True,
        )
        if analyze_res["returncode"] != 0:
            print(f"     ERROR: {analyze_res['stderr_tail'][-400:]}", flush=True)

        tabs_cmd = [
            str(VENV_PYTHON),
            str(EXTRACT_TABS_CLI),
            str(mp4),
            "--output-dir",
            str(out_dir),
        ]
        print(f"  -> Running extract_tabs_cli.py ...", flush=True)
        tabs_res = _run_subprocess(tabs_cmd, timeout_sec=600)
        print(
            f"  <- extract_tabs_cli.py rc={tabs_res['returncode']} ({tabs_res['elapsed_sec']:.1f}s)",
            flush=True,
        )
        if tabs_res["returncode"] != 0:
            print(f"     ERROR: {tabs_res['stderr_tail'][-400:]}", flush=True)

        row = {
            "index": idx,
            "filename": mp4.name,
            "stem": stem,
            "mp4_path": str(mp4),
            "output_dir": str(out_dir),
            "analyze": analyze_res,
            "tabs": tabs_res,
            "total_elapsed_sec": round(
                analyze_res["elapsed_sec"] + tabs_res["elapsed_sec"], 2
            ),
            "has_analysis_json": (out_dir / "analysis_result.json").exists(),
            "has_tab_timeline_json": (out_dir / "tab_timeline.json").exists(),
        }
        existing_by_stem[stem] = row
        # Keep full ordered list by mp4_files
        ordered = [existing_by_stem[f.stem] for f in mp4_files if f.stem in existing_by_stem]
        BATCH_RESULTS_JSON.write_text(
            json.dumps(
                {
                    "total_mp4_files": total,
                    "batch_wall_sec": round(time.perf_counter() - batch_t0, 2),
                    "songs": ordered,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print(
        f"\n[batch] All done in {time.perf_counter() - batch_t0:.1f}s. Saved to {BATCH_RESULTS_JSON}",
        flush=True,
    )


def summarize_results() -> None:
    if not BATCH_RESULTS_JSON.exists():
        raise RuntimeError(f"Missing {BATCH_RESULTS_JSON}")

    batch = json.loads(BATCH_RESULTS_JSON.read_text(encoding="utf-8"))
    songs = batch.get("songs", [])

    archetype_counter: Counter[str] = Counter()
    texture_counter: Counter[str] = Counter()
    boost_on_segs = 0
    comp_on_segs = 0
    delay_on_segs = 0
    reverb_on_segs = 0
    mod_on_segs = 0
    total_segs = 0

    analyze_ok = 0
    tabs_ok = 0
    tab_detected = 0
    total_tab_pages = 0
    tab_page_counts: List[int] = []
    tab_confidences: List[float] = []
    analyze_times: List[float] = []
    tabs_times: List[float] = []
    total_times: List[float] = []
    detailed_rows: List[Dict[str, Any]] = []

    for row in songs:
        out_dir = Path(row["output_dir"])
        a_ok = row["analyze"]["returncode"] == 0 and (out_dir / "analysis_result.json").exists()
        t_ok = row["tabs"]["returncode"] == 0
        if a_ok:
            analyze_ok += 1
        if t_ok:
            tabs_ok += 1

        analyze_times.append(row["analyze"]["elapsed_sec"])
        tabs_times.append(row["tabs"]["elapsed_sec"])
        total_times.append(row["total_elapsed_sec"])

        analysis_data = None
        if (out_dir / "analysis_result.json").exists():
            analysis_data = json.loads((out_dir / "analysis_result.json").read_text(encoding="utf-8"))

        tab_data = None
        if (out_dir / "tab_timeline.json").exists():
            tab_data = json.loads((out_dir / "tab_timeline.json").read_text(encoding="utf-8"))

        seg_summaries = []
        if analysis_data:
            for seg in analysis_data.get("segments", []):
                total_segs += 1
                anchor = seg.get("matched_anchor_name", "?")
                archetype_counter[anchor] += 1
                texture_counter[seg.get("playing_texture", "?")] += 1
                sc = seg.get("signal_chain", {})
                dsp = seg.get("dsp_features", {})
                b_on = bool(sc.get("boost", {}).get("enabled"))
                c_on = bool(sc.get("compressor", {}).get("enabled"))
                d_on = bool(sc.get("delay", {}).get("enabled"))
                r_on = bool(sc.get("reverb", {}).get("enabled"))
                m_on = bool(sc.get("modulation", {}).get("enabled"))
                if b_on:
                    boost_on_segs += 1
                if c_on:
                    comp_on_segs += 1
                if d_on:
                    delay_on_segs += 1
                if r_on:
                    reverb_on_segs += 1
                if m_on:
                    mod_on_segs += 1
                seg_summaries.append(
                    {
                        "segment_id": seg.get("segment_id"),
                        "start_sec": seg.get("start_sec"),
                        "end_sec": seg.get("end_sec"),
                        "anchor": anchor,
                        "match_score": seg.get("match_score"),
                        "texture": seg.get("playing_texture"),
                        "gain_score": dsp.get("gain_score"),
                        "crest_db": dsp.get("crest_factor_db"),
                        "mid_hump_db": dsp.get("mid_hump_ratio_db"),
                        "rt60": dsp.get("rt60_proxy_sec"),
                        "median_f0": dsp.get("median_f0_hz"),
                        "boost": b_on,
                        "boost_type": sc.get("boost", {}).get("type") if b_on else None,
                        "comp": c_on,
                        "delay": d_on,
                        "delay_ms": sc.get("delay", {}).get("time_ms") if d_on else None,
                        "reverb": r_on,
                        "mod": sc.get("modulation", {}).get("type") if m_on else None,
                    }
                )

        has_tab = bool(tab_data and tab_data.get("has_tab_overlay"))
        tab_conf = None
        tab_pages = 0
        tab_roi = None
        if has_tab:
            tab_detected += 1
            tab_pages = len(tab_data.get("pages", []))
            total_tab_pages += tab_pages
            tab_page_counts.append(tab_pages)
            roi = tab_data.get("roi") or {}
            tab_conf = roi.get("confidence")
            if tab_conf is not None:
                tab_confidences.append(float(tab_conf))
            tab_roi = {
                "x": roi.get("x"),
                "y": roi.get("y"),
                "w": roi.get("w"),
                "h": roi.get("h"),
                "frame_w": roi.get("frame_w"),
                "frame_h": roi.get("frame_h"),
                "line_spacing_px": roi.get("line_spacing_px"),
            }

        detailed_rows.append(
            {
                "index": row["index"],
                "stem": row["stem"],
                "duration_sec": analysis_data.get("duration_sec") if analysis_data else (tab_data.get("duration_sec") if tab_data else None),
                "bpm": analysis_data.get("bpm") if analysis_data else None,
                "key_hint": analysis_data.get("key_hint") if analysis_data else None,
                "num_segments": len(seg_summaries),
                "segments": seg_summaries,
                "has_tab": has_tab,
                "tab_confidence": tab_conf,
                "tab_pages": tab_pages,
                "tab_roi": tab_roi,
                "analyze_sec": row["analyze"]["elapsed_sec"],
                "tabs_sec": row["tabs"]["elapsed_sec"],
                "total_sec": row["total_elapsed_sec"],
                "analyze_ok": a_ok,
                "tabs_ok": t_ok,
                "analyze_error": row["analyze"]["error"],
                "tabs_error": row["tabs"]["error"],
            }
        )

    summary = {
        "total_songs": len(songs),
        "analyze_ok": analyze_ok,
        "analyze_fail": len(songs) - analyze_ok,
        "tabs_ok": tabs_ok,
        "tabs_fail": len(songs) - tabs_ok,
        "both_ok": sum(1 for r in detailed_rows if r["analyze_ok"] and r["tabs_ok"]),
        "sum_analyze_sec": round(sum(analyze_times), 2),
        "sum_tabs_sec": round(sum(tabs_times), 2),
        "sum_total_sec": round(sum(total_times), 2),
        "avg_total_sec": round(sum(total_times) / max(len(total_times), 1), 2),
        "avg_analyze_sec": round(sum(analyze_times) / max(len(analyze_times), 1), 2),
        "avg_tabs_sec": round(sum(tabs_times) / max(len(tabs_times), 1), 2),
        "total_segments": total_segs,
        "archetype_distribution": dict(archetype_counter.most_common()),
        "texture_distribution": dict(texture_counter.most_common()),
        "fx_activation": {
            "boost_on": boost_on_segs,
            "comp_on": comp_on_segs,
            "delay_on": delay_on_segs,
            "reverb_on": reverb_on_segs,
            "mod_on": mod_on_segs,
        },
        "tab_detected_count": tab_detected,
        "tab_detection_rate": round(tab_detected / max(len(songs), 1), 4),
        "avg_tab_pages_when_detected": round(
            total_tab_pages / max(tab_detected, 1), 2
        ),
        "avg_tab_pages_overall": round(total_tab_pages / max(len(songs), 1), 2),
        "avg_tab_confidence": round(
            sum(tab_confidences) / max(len(tab_confidences), 1), 3
        )
        if tab_confidences
        else 0.0,
        "songs": detailed_rows,
    }
    summary_path = OUTPUT_ROOT / "summary_stats.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[summary] Saved to {summary_path}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "songs"}, indent=2, ensure_ascii=False))


def fetch_and_rename_titles(bvid: str = "BV1rdPJznExJ", download_dir: Path = DOWNLOAD_DIR) -> None:
    api_url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": f"https://www.bilibili.com/video/{bvid}/",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("code") != 0:
        raise RuntimeError(f"Bilibili API error: {data}")

    vdata = data["data"]
    pages = vdata.get("pages", [])
    ugc_season = vdata.get("ugc_season")
    print(f"[titles] Video title: {vdata.get('title')}", flush=True)
    print(f"[titles] Multi-P pages count: {len(pages)}", flush=True)
    if ugc_season:
        eps = [ep for sec in ugc_season.get("sections", []) for ep in sec.get("episodes", [])]
        print(f"[titles] ugc_season title='{ugc_season.get('title')}', episodes={len(eps)}", flush=True)

    renamed = []
    for p in pages:
        idx = int(p["page"])
        part_title = p.get("part") or f"part_{idx:02d}"
        safe = sanitize_filename(part_title, max_len=64)
        new_path = download_dir / f"{idx:02d}_{safe}.mp4"
        old_candidates = sorted(download_dir.glob(f"{idx:02d}_*.mp4"))
        if new_path.exists():
            cur_path = new_path
        elif old_candidates:
            old_path = old_candidates[0]
            old_path.rename(new_path)
            cur_path = new_path
            print(f"[titles] Renamed: {old_path.name} -> {new_path.name}", flush=True)
        else:
            cur_path = None
            print(f"[titles] MISSING file for P{idx:02d}: {part_title}", flush=True)
        renamed.append(
            {
                "index": idx,
                "cid": p.get("cid"),
                "part_title": part_title,
                "api_duration_sec": p.get("duration"),
                "file_path": str(cur_path) if cur_path else None,
            }
        )

    MANIFEST_JSON.write_text(
        json.dumps(
            {
                "bvid": bvid,
                "source_url": VIDEO_URL,
                "video_title": vdata.get("title"),
                "uploader": (vdata.get("owner") or {}).get("name"),
                "total_pages": len(pages),
                "has_ugc_season": bool(ugc_season),
                "items": renamed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[titles] Updated {MANIFEST_JSON}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch end-to-end test for BV1rdPJznExJ (21 songs)")
    parser.add_argument("--download", action="store_true", help="Download all parts via yt_dlp")
    parser.add_argument("--rename-titles", action="store_true", help="Fetch real Bilibili multi-P titles and rename MP4s")
    parser.add_argument("--run", action="store_true", help="Run analyze_cli.py + extract_tabs_cli.py sequentially")
    parser.add_argument("--resume", action="store_true", help="Skip already succeeded songs during --run")
    parser.add_argument("--start", type=int, default=1, help="1-based start index for --run")
    parser.add_argument("--end", type=int, default=None, help="1-based end index (inclusive) for --run")
    parser.add_argument("--summary", action="store_true", help="Aggregate JSON outputs into summary_stats.json")
    args = parser.parse_args()

    if args.download:
        download_all()
    if args.rename_titles:
        fetch_and_rename_titles()
    if args.run:
        run_batch(resume=args.resume, start_index=args.start, end_index=args.end)
    if args.summary:
        summarize_results()
    if not (args.download or args.rename_titles or args.run or args.summary):
        parser.print_help()


if __name__ == "__main__":
    main()
