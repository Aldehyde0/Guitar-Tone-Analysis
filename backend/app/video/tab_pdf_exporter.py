from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


def _register_cjk_font() -> str:
    """Register a Windows CJK TrueType font so Chinese/Japanese song titles and tone notes never render as tofu."""
    font_name = "ToneCraftCJK"
    if font_name in pdfmetrics.getRegisteredFontNames():
        return font_name

    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\msjh.ttc"),
    ]
    for fp in candidates:
        if fp.exists():
            try:
                pdfmetrics.registerFont(TTFont(font_name, str(fp), subfontIndex=0))
                return font_name
            except Exception:
                continue
    return "Helvetica"


def purify_tab_image_for_print(img_path: Path) -> Image.Image:
    """Convert raw video-cropped TAB PNG into crisp, print-ready black-on-white sheet music.

    Handles both light-background and dark-background TAB videos, suppresses colored video
    background bleed and saturated playhead cursor bars, and preserves thin 6-line staves & fret digits.
    """
    raw_bytes = np.fromfile(str(img_path), dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        return Image.open(img_path).convert("RGB")

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Detect whether TAB is light-ink-on-dark-background (e.g. black/dark video overlay)
    border_med = float(np.median(gray))
    is_dark_bg = border_med < 110.0

    if is_dark_bg:
        # Invert dark-background TAB so print PDF uses clean white paper + dark ink
        gray = 255 - gray

    # Suppress bright colored translucent playhead highlight bars WITHOUT erasing colored active fret ink
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    colored_cursor = (sat > 95) & (val > 145) & (gray > 125)
    if np.any(colored_cursor):
        med_blur = cv2.medianBlur(gray, 9)
        gray = np.where(colored_cursor, np.maximum(gray, med_blur), gray)

    # Local illumination normalization removes uneven video background blotches
    bg_est = cv2.medianBlur(gray, 31)
    bg_est = np.maximum(bg_est, 1)
    norm = np.clip((gray.astype(np.float32) / bg_est.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)

    # Stretch contrast gently: crisp pure-white paper (>=218 -> 255) & rich dark ink
    clean = np.clip((norm.astype(np.float32) - 45.0) * (255.0 / 172.0), 0, 255).astype(np.uint8)
    clean[clean > 228] = 255

    # Trim tiny outer border artifacts (2px)
    h, w = clean.shape
    if h > 16 and w > 32:
        clean = clean[2 : h - 2, 2 : w - 2]

    return Image.fromarray(clean, mode="L").convert("RGB")


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _find_segment_at(segments: List[Dict[str, Any]], t_sec: float) -> Optional[Dict[str, Any]]:
    for seg in segments:
        if float(seg["start_sec"]) <= t_sec <= float(seg["end_sec"]):
            return seg
    return segments[0] if segments else None


def export_tab_pdf(out_dir: Path, force: bool = False) -> Path:
    """Export a clean, denoised, A4 printable guitar TAB PDF with ToneCraft tone-change annotations."""
    analysis_path = out_dir / "analysis_result.json"
    tab_path = out_dir / "tab_timeline.json"
    if not analysis_path.exists() or not tab_path.exists():
        raise FileNotFoundError("该曲目缺少分析结果或同步六线谱数据")

    pdf_path = out_dir / "sheet_music.pdf"
    if pdf_path.exists() and not force:
        return pdf_path

    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    tab_data = json.loads(tab_path.read_text(encoding="utf-8"))
    pages = tab_data.get("pages", [])
    if not pages:
        raise ValueError("该曲目未检出六线谱页面，无法导出 PDF")

    font_name = _register_cjk_font()
    title = Path(analysis["source_file"]).stem
    bpm = float(analysis.get("bpm", 120.0))
    key_hint = str(analysis.get("key_hint", ""))
    dur_sec = float(analysis.get("duration_sec", 0.0))
    segments: List[Dict[str, Any]] = analysis.get("segments", [])
    gear = analysis.get("gear_profile", {})

    page_w, page_h = A4
    margin_x = 14 * mm
    margin_top = 14 * mm
    margin_bot = 14 * mm
    usable_w = page_w - 2 * margin_x

    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    c.setTitle(f"{title} — ToneCraft 六线谱")
    c.setAuthor("ToneCraft Studio")

    def _draw_footer(page_num: int) -> None:
        c.setStrokeColor(colors.HexColor("#DCDFE6"))
        c.setLineWidth(0.5)
        c.line(margin_x, margin_bot - 3 * mm, page_w - margin_x, margin_bot - 3 * mm)
        c.setFont(font_name, 8)
        c.setFillColor(colors.HexColor("#6B7280"))
        c.drawString(margin_x, margin_bot - 7.5 * mm, f"ToneCraft Studio · 同步六线谱与电吉他音色方案")
        c.drawRightString(page_w - margin_x, margin_bot - 7.5 * mm, f"第 {page_num} 页")

    # --- Page 1 Header + Tone Segment Summary ---
    cur_y = page_h - margin_top
    pdf_page_idx = 1

    c.setFont(font_name, 14)
    c.setFillColor(colors.HexColor("#111827"))
    short_title = title if len(title) <= 44 else title[:42] + "…"
    c.drawString(margin_x, cur_y - 4 * mm, short_title)
    cur_y -= 9.5 * mm

    c.setFont(font_name, 9)
    c.setFillColor(colors.HexColor("#4B5563"))
    gear_str = f"{gear.get('guitar_pickup_config', 'HSS')} · {gear.get('gear_model_hint') or gear.get('gear_type', '')}"
    c.drawString(
        margin_x,
        cur_y,
        f"速度 {bpm:.0f} BPM   |   调性 {key_hint}   |   时长 {_fmt_mmss(dur_sec)}   |   共 {len(pages)} 页六线谱   |   适配设备：{gear_str}",
    )
    cur_y -= 5 * mm

    # Compact Tone Legend Box
    shown_segs = segments[:6]
    box_h = (6.5 + len(shown_segs) * 4.4) * mm
    c.setFillColor(colors.HexColor("#F8F9FA"))
    c.setStrokeColor(colors.HexColor("#E5E7EB"))
    c.setLineWidth(0.6)
    c.roundRect(margin_x, cur_y - box_h, usable_w, box_h, 2.5 * mm, fill=1, stroke=1)

    c.setFont(font_name, 8.5)
    c.setFillColor(colors.HexColor("#1F2937"))
    c.drawString(margin_x + 3 * mm, cur_y - 4.8 * mm, "分段音色切换参考（ToneRouter v2.1）：")
    line_y = cur_y - 9.4 * mm
    for seg in shown_segs:
        sc = seg["signal_chain"]
        amp = sc["amp"]
        boost_txt = "Boost开" if sc["boost"]["enabled"] else "Boost关"
        comp_txt = "压缩开" if sc["compressor"]["enabled"] else "压缩关"
        seg_line = (
            f"{seg['segment_id']} [{_fmt_mmss(seg['start_sec'])}-{_fmt_mmss(seg['end_sec'])}] "
            f"{seg['matched_anchor_name'][:18]}  |  Gain {amp['gain']:.1f}  "
            f"低/中/高 {amp['bass']:.1f}/{amp['mid']:.1f}/{amp['treble']:.1f}  |  {boost_txt} · {comp_txt}"
        )
        c.setFont(font_name, 7.8)
        c.setFillColor(colors.HexColor("#374151"))
        c.drawString(margin_x + 3.5 * mm, line_y, seg_line)
        line_y -= 4.3 * mm

    cur_y -= box_h + 6 * mm

    # --- Render Denoised TAB Strips ---
    last_seg_id: Optional[str] = None
    max_strip_h = 46 * mm

    for p in pages:
        img_file = Path(p["image_path"])
        if not img_file.exists():
            continue

        pil_img = purify_tab_image_for_print(img_file)
        iw, ih = pil_img.size
        aspect = ih / max(iw, 1)
        draw_w = usable_w
        draw_h = min(draw_w * aspect, max_strip_h)
        if draw_w * aspect > max_strip_h:
            draw_w = draw_h / max(aspect, 1e-4)

        header_h = 5.5 * mm
        needed_h = header_h + draw_h + 5.5 * mm

        if cur_y - needed_h < margin_bot + 2 * mm:
            _draw_footer(pdf_page_idx)
            c.showPage()
            pdf_page_idx += 1
            cur_y = page_h - margin_top

        mid_t = 0.5 * (float(p["start_sec"]) + float(p["end_sec"]))
        seg = _find_segment_at(segments, mid_t)
        seg_id = seg["segment_id"] if seg else None
        is_switch = seg_id is not None and seg_id != last_seg_id
        last_seg_id = seg_id

        # Strip Header Row
        c.setFont(font_name, 8.2)
        c.setFillColor(colors.HexColor("#111827"))
        label_left = f"{p['page_id']}   [{_fmt_mmss(p['start_sec'])} - {_fmt_mmss(p['end_sec'])}]"
        c.drawString(margin_x, cur_y - 3.6 * mm, label_left)

        if seg:
            amp = seg["signal_chain"]["amp"]
            badge_txt = (
                f"▶ 切换音色：{seg['segment_id']} {seg['matched_anchor_name']} (Gain {amp['gain']:.1f})"
                if is_switch
                else f"{seg['segment_id']} · {seg['matched_anchor_name']}"
            )
            c.setFont(font_name, 8.0)
            c.setFillColor(colors.HexColor("#B45309" if is_switch else "#6B7280"))
            c.drawRightString(page_w - margin_x, cur_y - 3.6 * mm, badge_txt)

        cur_y -= header_h

        # Draw Crisp Purified TAB Image
        img_buf = io.BytesIO()
        pil_img.save(img_buf, format="PNG", optimize=True)
        img_buf.seek(0)
        x_draw = margin_x + (usable_w - draw_w) * 0.5
        c.drawImage(ImageReader(img_buf), x_draw, cur_y - draw_h, width=draw_w, height=draw_h)

        # Light hair-line frame
        c.setStrokeColor(colors.HexColor("#E5E7EB"))
        c.setLineWidth(0.4)
        c.rect(x_draw, cur_y - draw_h, draw_w, draw_h, fill=0, stroke=1)

        cur_y -= draw_h + 5.5 * mm

    _draw_footer(pdf_page_idx)
    c.save()
    return pdf_path
