from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import find_peaks


@dataclass
class TabROI:
    x: int
    y: int
    w: int
    h: int
    frame_w: int
    frame_h: int
    staff_line_ys: List[int]
    line_spacing_px: float
    confidence: float


@dataclass
class TabPage:
    page_id: str
    start_sec: float
    end_sec: float
    keyframe_sec: float
    image_path: str
    matched_tone_segment: Optional[str] = None


@dataclass
class TabExtractionResult:
    source_video: str
    duration_sec: float
    has_tab_overlay: bool
    roi: Optional[TabROI]
    pages: List[TabPage]
    contact_sheet_path: Optional[str]


def _horizontal_line_profile(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract horizontal staff-line mask using local contrast (CLAHE + Sobel-Y) so thin white lines on bright video aren't washed out."""
    h, w = gray.shape
    # Local adaptive contrast enhancement prevents bright background highlights from suppressing thin staff lines
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enh = clahe.apply(gray)

    grad_y = np.abs(cv2.Sobel(enh, cv2.CV_32F, 0, 1, ksize=3))
    # Per-row local normalization blended with global normalization keeps faint staff regions visible
    row_p95 = np.percentile(grad_y, 95, axis=1, keepdims=True) + 1e-4
    global_p98 = float(np.percentile(grad_y, 98)) + 1e-4
    denom = np.maximum(row_p95 * 0.65 + global_p98 * 0.35, 12.0)
    grad_u8 = np.clip(grad_y / denom * 255.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(grad_u8, 42, 255, cv2.THRESH_BINARY)

    # Morphological opening with wide horizontal kernel keeps only long horizontal staff lines
    k_w = max(32, w // 16)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
    horiz_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, horiz_kernel)

    # Row density (0..1 fraction of frame width covered by long horizontal lines)
    row_profile = np.mean(horiz_mask > 0, axis=1).astype(np.float32)
    return horiz_mask, row_profile


def _find_evenly_spaced_staff_group(
    peak_ys: np.ndarray, peak_heights: np.ndarray
) -> Tuple[List[int], float, float]:
    """Find best cluster of >=5 evenly-spaced horizontal guitar TAB staff lines."""
    if len(peak_ys) < 5:
        return [], 0.0, 0.0

    best_group: List[int] = []
    best_spacing = 0.0
    best_score = 0.0

    # Try every adjacent pair as candidate spacing (6..42 px covers 360p..1080p)
    for i in range(len(peak_ys)):
        for j in range(i + 1, min(i + 4, len(peak_ys))):
            spacing = float(peak_ys[j] - peak_ys[i])
            if spacing < 5.0 or spacing > 44.0:
                continue

            # Greedily collect lines matching y0 + k * spacing within tolerance
            tol = max(2.2, spacing * 0.22)
            group = [int(peak_ys[i])]
            heights = [float(peak_heights[i])]
            expected = float(peak_ys[i]) + spacing
            for k in range(i + 1, len(peak_ys)):
                yk = float(peak_ys[k])
                if abs(yk - expected) <= tol:
                    group.append(int(peak_ys[k]))
                    heights.append(float(peak_heights[k]))
                    expected = yk + spacing
                elif yk > expected + tol:
                    # Allow skipping at most 1 occluded line? Prefer contiguous 5-6 lines
                    break

            if len(group) >= 5:
                # Guitar TAB has 6 lines (or 12 for 2 stacked staves). Prefer 6-line strength!
                n_lines = min(len(group), 6)
                diffs = np.diff(group[:n_lines])
                reg_penalty = float(np.std(diffs)) / max(spacing, 1.0)
                score = float(np.mean(heights[:n_lines])) * (n_lines / 6.0) * max(0.2, 1.0 - reg_penalty * 2.5)
                if score > best_score:
                    best_score = score
                    best_group = group[:6]
                    best_spacing = float(np.median(diffs))

    # Also check if there's a second 6-line staff immediately above or below (multi-row TAB)
    if best_group and best_spacing > 0:
        span = best_group[-1] - best_group[0]
        # Look for another strong cluster within 2.5x staff height
        extended = list(best_group)
        for y in peak_ys:
            yi = int(y)
            if yi not in extended:
                if (best_group[0] - span * 2.2 <= yi <= best_group[0] - best_spacing * 2.0) or (
                    best_group[-1] + best_spacing * 2.0 <= yi <= best_group[-1] + span * 2.2
                ):
                    extended.append(yi)
        # Only include extra peaks if they form at least 5 lines too
        extra_above = sorted([y for y in extended if y < best_group[0]])
        extra_below = sorted([y for y in extended if y > best_group[-1]])
        final_lines = list(best_group)
        if len(extra_above) >= 5:
            final_lines = extra_above[:6] + final_lines
        if len(extra_below) >= 5:
            final_lines = final_lines + extra_below[:6]
        return sorted(final_lines), best_spacing, best_score

    return [], 0.0, 0.0


def detect_tab_roi(video_path: Path, n_samples: int = 14) -> Tuple[Optional[TabROI], float]:
    """Automatically detect whether an MP4 contains a static 6-line guitar TAB region."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"无法打开视频文件: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = frame_count / fps if frame_count > 0 else 0.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if frame_count < 10 or frame_w == 0 or frame_h == 0:
            return None, duration_sec

        sample_indices = np.linspace(
            int(frame_count * 0.10), int(frame_count * 0.88), n_samples, dtype=int
        )
        avg_profile = np.zeros(frame_h, dtype=np.float32)
        avg_horiz = np.zeros((frame_h, frame_w), dtype=np.float32)
        valid = 0

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h_mask, prof = _horizontal_line_profile(gray)
            avg_profile += prof
            avg_horiz += (h_mask > 0).astype(np.float32)
            valid += 1
    finally:
        cap.release()

    if valid == 0:
        return None, duration_sec

    avg_profile /= valid
    avg_horiz /= valid

    # Peak detection on persistent horizontal lines (lowered threshold slightly for faint translucent white lines)
    peaks, props = find_peaks(avg_profile, height=0.14, distance=5, prominence=0.05)
    if len(peaks) < 5:
        return None, duration_sec

    staff_ys, spacing, score = _find_evenly_spaced_staff_group(peaks, props["peak_heights"])
    if not staff_ys or score < 0.12:
        return None, duration_sec

    # Compute tight bounding box with generous padding for chord diagrams, P.M., rhythm stems
    y_top = max(0, int(round(min(staff_ys) - spacing * 3.4)))
    y_bot = min(frame_h, int(round(max(staff_ys) + spacing * 2.4)))

    # Horizontal span where staff lines actually live; enforce wide-strip prior (>= 55% frame width)
    # so bright camera backgrounds never truncate the TAB strip into a narrow sliver!
    band_proj = np.mean(avg_horiz[min(staff_ys) : max(staff_ys) + 1, :], axis=0)
    xs = np.where(band_proj > 0.04)[0]
    if len(xs) > 20 and (int(xs[-1]) - int(xs[0])) >= int(frame_w * 0.55):
        x_left = max(0, int(xs[0]) - 16)
        x_right = min(frame_w, int(xs[-1]) + 16)
    else:
        x_left, x_right = 0, frame_w

    roi = TabROI(
        x=x_left,
        y=y_top,
        w=x_right - x_left,
        h=y_bot - y_top,
        frame_w=frame_w,
        frame_h=frame_h,
        staff_line_ys=staff_ys,
        line_spacing_px=round(spacing, 2),
        confidence=round(float(min(score * 1.4, 1.0)), 3),
    )
    return roi, round(duration_sec, 2)


def _frame_has_staff(roi_gray: np.ndarray) -> bool:
    _, prof = _horizontal_line_profile(roi_gray)
    peaks, _ = find_peaks(prof, height=0.22, distance=4)
    return len(peaks) >= 4


def _build_contact_sheet(
    pages: List[TabPage],
    output_path: Path,
    max_pages: int = 16,
    cols: int = 2,
) -> Optional[Path]:
    """Render a crisp multi-page TAB contact sheet preview with timestamps & tone badges."""
    if not pages:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    shown = pages[:max_pages]
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, max(3.0, rows * 2.5)), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    axes_flat = np.atleast_1d(axes).ravel()

    def _fmt(s: float) -> str:
        return f"{int(s // 60):02d}:{s % 60:04.1f}"

    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#1E293B")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx >= len(shown):
            ax.axis("off")
            continue
        p = shown[idx]
        img_bgr = cv2.imdecode(np.fromfile(p.image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        tone_badge = f"  |  {p.matched_tone_segment}" if p.matched_tone_segment else ""
        ax.set_title(
            f"{p.page_id}  [{_fmt(p.start_sec)} - {_fmt(p.end_sec)}]{tone_badge}",
            color="#F8FAFC",
            fontsize=9.5,
            loc="left",
            pad=4,
        )
        for sp in ax.spines.values():
            sp.set_color("#38BDF8")
            sp.set_linewidth(1.0)

    fig.suptitle(
        f"MP4 六线谱自动裁剪与时间轴同步预览（展示前 {len(shown)} / 共 {len(pages)} 页）",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def extract_tab_pages_from_video(
    video_path: Path,
    output_dir: Path,
    tone_segments: Optional[List[dict]] = None,
    sample_fps: float = 2.0,
    page_change_threshold: float = 0.065,
    min_page_sec: float = 1.5,
) -> TabExtractionResult:
    """
    Detect 6-line guitar TAB overlay in an MP4, deduplicate page flips (ignoring moving playhead cursors),
    save clean cropped PNG pages, and align each page with audio tone segments.
    """
    roi, duration_sec = detect_tab_roi(video_path)
    if roi is None:
        return TabExtractionResult(
            source_video=str(video_path),
            duration_sec=duration_sec,
            has_tab_overlay=False,
            roi=None,
            pages=[],
            contact_sheet_path=None,
        )

    cap = cv2.VideoCapture(str(video_path))
    pages_dir = output_dir / "tab_pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Stream pages directly to PNG on page-flip so RAM never accumulates hundreds of HD frames!
    pages_meta: List[Tuple[float, float, float, str]] = []
    anchor_norm: Optional[np.ndarray] = None
    cur_start: Optional[float] = None
    cur_frames: List[Tuple[float, np.ndarray]] = []

    def _flush_page(s_sec: float, e_sec: float, frames_list: List[Tuple[float, np.ndarray]]) -> None:
        if not frames_list or (e_sec - s_sec) < min_page_sec * 0.75:
            return
        mid_idx = len(frames_list) // 2
        kf_sec, best_crop = frames_list[mid_idx]
        page_idx = len(pages_meta) + 1
        page_id = f"P{page_idx:02d}"
        fname = f"{page_id}_{int(s_sec // 60):02d}m{int(s_sec % 60):02d}s.png"
        out_img = pages_dir / fname
        ok_enc, buf = cv2.imencode(".png", best_crop)
        if ok_enc:
            buf.tofile(str(out_img))
            pages_meta.append((s_sec, e_sec, kf_sec, str(out_img)))

    def _ink_mask(crop_bgr: np.ndarray) -> np.ndarray:
        """Extract foreground note/digit ink mask (invariant to whitespace density & font thickness)."""
        g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        g_small = cv2.resize(g, (480, max(64, int(480 * g.shape[0] / max(g.shape[1], 1)))))
        # Adaptive background subtraction captures both dark-on-light and light-on-dark notes
        bg = cv2.medianBlur(g_small, 21)
        diff_bg = cv2.absdiff(g_small, bg)
        _, ink = cv2.threshold(diff_bg, 22, 255, cv2.THRESH_BINARY)
        # Remove long static horizontal staff lines so ONLY digits/symbols/barlines remain!
        h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1))
        staff_only = cv2.morphologyEx(ink, cv2.MORPH_OPEN, h_k)
        digits_only = cv2.subtract(ink, staff_only)
        # Slightly dilate digits by 1px to absorb 1px video compression jitter
        return cv2.dilate(digits_only, np.ones((2, 2), np.uint8)) > 0

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step_frames = max(1, int(round(fps / sample_fps)))
        frame_idx = 0
        while True:
            grabbed = cap.grab()
            if not grabbed:
                break
            if frame_idx % step_frames != 0:
                frame_idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                frame_idx += 1
                continue
            t_sec = frame_idx / fps
            crop = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            crop_gray_full = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            if not _frame_has_staff(crop_gray_full):
                if cur_frames and cur_start is not None:
                    _flush_page(cur_start, t_sec, cur_frames)
                    cur_frames.clear()
                    cur_start = None
                    anchor_norm = None
                frame_idx += 1
                continue

            ink = _ink_mask(crop)
            if anchor_norm is None:
                anchor_norm = ink
                cur_start = t_sec
                cur_frames = [(t_sec, crop.copy())]
            else:
                union = int(np.sum(anchor_norm | ink))
                inter = int(np.sum(anchor_norm & ink))
                # Ink Jaccard distance: ~0.05-0.25 when only cursor moves; >0.45 on new notes/page flip!
                ink_dist = 1.0 - (inter / union) if union > 20 else 0.0
                if ink_dist >= 0.45:
                    if cur_start is not None and (t_sec - cur_start) >= min_page_sec:
                        _flush_page(cur_start, t_sec, cur_frames)
                    cur_frames.clear()
                    anchor_norm = ink
                    cur_start = t_sec
                    cur_frames = [(t_sec, crop.copy())]
                else:
                    if len(cur_frames) < 5:
                        cur_frames.append((t_sec, crop.copy()))

            frame_idx += 1

        if cur_frames and cur_start is not None:
            _flush_page(cur_start, duration_sec, cur_frames)
            cur_frames.clear()
    finally:
        cap.release()

    def _match_tone_label(mid_t: float) -> Optional[str]:
        if not tone_segments:
            return None
        for seg in tone_segments:
            if float(seg["start_sec"]) <= mid_t <= float(seg["end_sec"]):
                return f"{seg['segment_id']}: {seg['matched_anchor_name']}"
        return None

    pages: List[TabPage] = []
    for idx_p, (s_sec, e_sec, kf_sec, out_img_str) in enumerate(pages_meta, start=1):
        mid_t = 0.5 * (s_sec + e_sec)
        pages.append(
            TabPage(
                page_id=f"P{idx_p:02d}",
                start_sec=round(s_sec, 2),
                end_sec=round(e_sec, 2),
                keyframe_sec=round(kf_sec, 2),
                image_path=out_img_str,
                matched_tone_segment=_match_tone_label(mid_t),
            )
        )

    contact_sheet = _build_contact_sheet(pages, output_dir / "tab_contact_sheet.png")
    result = TabExtractionResult(
        source_video=str(video_path),
        duration_sec=duration_sec,
        has_tab_overlay=True,
        roi=roi,
        pages=pages,
        contact_sheet_path=str(contact_sheet) if contact_sheet else None,
    )

    timeline_json = output_dir / "tab_timeline.json"
    timeline_json.write_text(
        json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result
