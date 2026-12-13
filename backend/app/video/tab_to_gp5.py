from __future__ import annotations

import gc
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import guitarpro as gp
import numpy as np
from PIL import Image
from scipy.signal import find_peaks

from app.video.tab_pdf_exporter import purify_tab_image_for_print

DEFAULT_VLM_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_VLM_DIR = BACKEND_ROOT / "data" / "models" / "Qwen2.5-VL-3B-Instruct"
LOCAL_HF_CACHE = BACKEND_ROOT / "data" / "models" / "hf_cache"

_DENOM_TO_QUARTERS = {1: 4.0, 2: 2.0, 4: 1.0, 8: 0.5, 16: 0.25, 32: 0.125}


@dataclass
class VLMHardwarePlan:
    model_id: str
    device: str
    use_4bit: bool
    dtype_str: str
    gpu_name: Optional[str]
    vram_gb: float
    ram_free_gb: float
    reason: str


@dataclass
class DetectedNoteToken:
    bar_idx: int
    string_num: int  # 1 (high E, top) .. 6 (low E, bottom)
    cx: float
    cy: float
    rel_x: float  # 0..1 position inside its measure
    crop: Image.Image
    fret: Optional[int] = None  # 0..24, or -1 for dead note 'x'


def detect_vlm_hardware_plan(model_id: str = DEFAULT_VLM_MODEL_ID) -> VLMHardwarePlan:
    """Inspect local GPU VRAM & RAM and pick the safest quantization plan for local VLM execution."""
    import importlib.util
    import psutil
    import torch

    vm = psutil.virtual_memory()
    ram_free_gb = round(vm.available / (1024**3), 2)
    has_bnb = bool(importlib.util.find_spec("bitsandbytes"))

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        gpu_name = props.name
        if vram_gb >= 12.0:
            return VLMHardwarePlan(
                model_id=model_id,
                device="cuda:0",
                use_4bit=False,
                dtype_str="bfloat16",
                gpu_name=gpu_name,
                vram_gb=vram_gb,
                ram_free_gb=ram_free_gb,
                reason=f"{gpu_name} ({vram_gb} GB VRAM) 充裕，使用原生 bfloat16 推理",
            )
        if has_bnb and vram_gb >= 5.5:
            return VLMHardwarePlan(
                model_id=model_id,
                device="cuda:0",
                use_4bit=True,
                dtype_str="nf4_4bit_bf16",
                gpu_name=gpu_name,
                vram_gb=vram_gb,
                ram_free_gb=ram_free_gb,
                reason=f"{gpu_name} ({vram_gb} GB VRAM) 采用 4-bit NF4 量化运行 Qwen2.5-VL-3B（约占 2.4 GB 显存，安全不爆显存）",
            )
        return VLMHardwarePlan(
            model_id=model_id,
            device="cuda:0",
            use_4bit=False,
            dtype_str="float16",
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            ram_free_gb=ram_free_gb,
            reason=f"{gpu_name} ({vram_gb} GB VRAM) 使用 float16 推理",
        )

    return VLMHardwarePlan(
        model_id=model_id,
        device="cpu",
        use_4bit=False,
        dtype_str="float32",
        gpu_name=None,
        vram_gb=0.0,
        ram_free_gb=ram_free_gb,
        reason="未检测到 CUDA GPU，回退至 CPU 推理",
    )


def _find_six_staff_lines(gray: np.ndarray) -> Tuple[List[int], float]:
    """Locate the exact Y coordinates of the 6 guitar TAB staff lines inside a purified TAB strip."""
    h, w = gray.shape
    ink = (gray < 210).astype(np.uint8) * 255
    k_w = max(40, w // 14)
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)))
    row_density = np.mean(horiz > 0, axis=1)

    peaks, props = find_peaks(row_density, height=0.22, distance=max(4, h // 40), prominence=0.05)
    if len(peaks) >= 6:
        # Find best 6 evenly-spaced lines
        best_group: List[int] = []
        best_score = -1.0
        best_sp = 12.0
        for i in range(len(peaks)):
            for j in range(i + 1, min(i + 3, len(peaks))):
                sp = float(peaks[j] - peaks[i])
                if sp < 5.0 or sp > h * 0.22:
                    continue
                tol = max(2.2, sp * 0.25)
                grp = [int(peaks[i])]
                hts = [float(props["peak_heights"][i])]
                exp_y = float(peaks[i]) + sp
                for k in range(i + 1, len(peaks)):
                    yk = float(peaks[k])
                    if abs(yk - exp_y) <= tol:
                        grp.append(int(peaks[k]))
                        hts.append(float(props["peak_heights"][k]))
                        exp_y = yk + sp
                        if len(grp) == 6:
                            break
                    elif yk > exp_y + tol:
                        break
                if len(grp) == 6:
                    sc = float(np.mean(hts)) - float(np.std(np.diff(grp))) / max(sp, 1.0)
                    if sc > best_score:
                        best_score = sc
                        best_group = grp
                        best_sp = float(np.median(np.diff(grp)))
        if len(best_group) == 6:
            return best_group, best_sp

    # Fallback: evenly divide central staff band
    y0, y1 = int(h * 0.28), int(h * 0.72)
    ys = [int(round(v)) for v in np.linspace(y0, y1, 6)]
    return ys, float((y1 - y0) / 5.0)


def _find_vertical_barlines(gray: np.ndarray, staff_ys: List[int]) -> List[int]:
    """Locate vertical barline X positions spanning the 6-string staff height."""
    h, w = gray.shape
    y_top, y_bot = staff_ys[0], staff_ys[-1]
    span = max(y_bot - y_top, 10)
    band = (gray[y_top : y_bot + 1, :] < 200).astype(np.uint8) * 255
    vert = cv2.morphologyEx(
        band, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, int(span * 0.88))))
    )
    col_density = np.mean(vert > 0, axis=0)
    # Allow narrower bars (e.g. single rest bars ~4% width) while merging double-barlines / box edges
    peaks, props = find_peaks(col_density, height=0.80, distance=max(22, w // 28))

    # Merge peaks that belong to the same barline + highlight-box border (< 3.5% width)
    raw_bars = [(int(x), float(col_density[int(x)])) for x in peaks if int(w * 0.035) < int(x) < int(w * 0.99)]
    bars: List[int] = []
    min_gap = max(28, int(w * 0.038))
    for bx, score in raw_bars:
        if bars and (bx - bars[-1]) < min_gap:
            continue
        bars.append(bx)

    if not bars or bars[0] > int(w * 0.14):
        bars = [int(w * 0.05)] + bars
    # Always keep the trailing bar even if it's near the right margin (e.g. Bar 6)
    if w - bars[-1] > int(w * 0.045):
        bars.append(w - 3)
    return sorted(bars)


def extract_note_tokens_with_opencv(img_path: Path) -> Tuple[int, List[DetectedNoteToken]]:
    """Deterministic OpenCV geometry extractor: locates 6 strings, barlines, and isolated per-string note crops.

    Uses per-string horizontal slicing + slur-immune vertical projection splitting so:
      - Stacked chord notes (e.g. double 'X' on strings 3 & 4) NEVER bleed into each other's crops
      - Slurred notes (e.g. '13⌒15', '13⌒14') cleanly split into separate fret crops
      - 100% deterministic string (1..6) and measure assignment, leaving ONLY isolated digit OCR to Qwen2.5-VL!
    """
    pil_clean = purify_tab_image_for_print(img_path)
    gray = np.array(pil_clean.convert("L"))
    h, w = gray.shape

    staff_ys, spacing = _find_six_staff_lines(gray)
    bar_xs = _find_vertical_barlines(gray, staff_ys)
    n_bars = max(1, len(bar_xs) - 1)

    # Create dark-ink mask & erase long horizontal staff lines + vertical barlines & in-staff note stems
    # Note: v_lines uses 1.15 * spacing on raw `ink` BEFORE h_lines slices stems into per-string stubs!
    ink = (gray < 190).astype(np.uint8) * 255
    h_lines = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(26, int(spacing * 2.4)), 1))
    )
    v_lines = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(spacing * 1.15))))
    )
    no_staff = cv2.subtract(ink, cv2.dilate(h_lines, np.ones((2, 1), np.uint8)))
    no_staff = cv2.subtract(no_staff, cv2.dilate(v_lines, np.ones((1, 3), np.uint8)))

    # Filter out tall multi-string symbols (8th/16th/quarter rests, bend arrows, TAB clef)
    # on the full un-sliced no_staff mask BEFORE per-string slicing.
    # Real fret digits & 'X' dead-notes stay bounded inside <= 0.95 * spacing vertically,
    # whereas rest glyphs (8th ~1.14x, 16th/quarter ~1.74-1.95x) span > 1.08 * spacing continuously.
    tall_mask = np.zeros_like(no_staff)
    n_full, full_labels, full_stats, _ = cv2.connectedComponentsWithStats(no_staff, connectivity=8)
    tall_h_thresh = spacing * 1.08
    for lbl in range(1, n_full):
        _, _, f_bw, f_bh, _ = full_stats[lbl]
        if f_bh > tall_h_thresh:
            tall_mask[full_labels == lbl] = 255
    if np.any(tall_mask):
        no_staff = cv2.subtract(no_staff, tall_mask)

    # Auto-detect whether fret numbers are centered ON staff lines (dy≈0) or resting ABOVE them (dy≈-0.3*spacing)
    offsets: List[float] = []
    probe_top = max(0, int(staff_ys[0] - spacing * 0.7))
    probe_bot = min(h, int(staff_ys[-1] + spacing * 0.5))
    probe_mask = np.zeros_like(no_staff)
    probe_mask[probe_top:probe_bot, bar_xs[0] + 6 : bar_xs[-1] - 4] = no_staff[
        probe_top:probe_bot, bar_xs[0] + 6 : bar_xs[-1] - 4
    ]
    n_p, _, st_p, c_p = cv2.connectedComponentsWithStats(probe_mask, connectivity=8)
    for lbl in range(1, n_p):
        _, _, bw, bh, _ = st_p[lbl]
        if int(spacing * 0.42) <= bh <= int(spacing * 0.95) and int(spacing * 0.16) <= bw <= int(spacing * 0.85):
            cy_p = float(c_p[lbl][1])
            nearest_sy = min(staff_ys, key=lambda sy: abs(cy_p - sy))
            diff = cy_p - nearest_sy
            if -spacing * 0.48 <= diff <= spacing * 0.35:
                offsets.append(diff)
    digit_dy = float(np.median(offsets)) if len(offsets) >= 4 else 0.0
    digit_dy = float(np.clip(digit_dy, -spacing * 0.38, spacing * 0.15))

    # Build clean staff-, stem-, and rest-erased grayscale image for crystal-clear digit crops
    clean_crop_gray = gray.copy()
    staff_erase_mask = (cv2.dilate(h_lines, np.ones((1, 1), np.uint8)) > 0) | (
        cv2.dilate(v_lines, np.ones((1, 3), np.uint8)) > 0
    )
    clean_crop_gray[staff_erase_mask] = 255
    if np.any(tall_mask):
        clean_crop_gray[cv2.dilate(tall_mask, np.ones((2, 2), np.uint8)) > 0] = 255

    tokens: List[DetectedNoteToken] = []
    min_h = max(6, int(spacing * 0.38))
    max_h = max(14, int(spacing * 1.15))
    min_w = max(4, int(spacing * 0.22))
    max_single_fret_w = max(24, int(spacing * 1.65))
    merge_w = max(3, int(round(spacing * 0.24)))  # Joins '1'+'3' -> '13' without bridging slurs!

    for s_idx, sy in enumerate(staff_ys):
        string_num = s_idx + 1
        # Tight per-string vertical strip centered on actual digit baseline (slices off slurs & adjacent strings!)
        center_y = sy + digit_dy
        y_lo = max(0, int(round(center_y - spacing * 0.44)))
        y_hi = min(h, int(round(center_y + spacing * 0.44)))
        if y_hi - y_lo < 6:
            continue

        strip = no_staff[y_lo:y_hi, :].copy()
        # Erase narrow vertical strips right on barlines so barline stubs never form tokens
        for bx in bar_xs:
            bx0 = max(0, bx - max(3, int(spacing * 0.22)))
            bx1 = min(w, bx + max(3, int(spacing * 0.22)))
            strip[:, bx0:bx1] = 0

        # Use core vertical band (skip top 22% where slur arcs sit!) for connected-component horizontal grouping
        core_top = int((y_hi - y_lo) * 0.22)
        core_bot = max(core_top + 4, int((y_hi - y_lo) * 0.92))
        core_strip = np.zeros_like(strip)
        core_strip[core_top:core_bot, :] = strip[core_top:core_bot, :]

        merged = cv2.dilate(core_strip, cv2.getStructuringElement(cv2.MORPH_RECT, (merge_w, 2)))
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

        # Collect candidate x-ranges (splitting any super-wide blob along vertical ink valleys)
        x_boxes: List[Tuple[int, int]] = []
        for lbl in range(1, num_labels):
            x, _, bw, bh, _ = stats[lbl]
            if bh < max(4, int(min_h * 0.65)) or bw < min_w:
                continue
            if x + bw < bar_xs[0] + 4 or x > bar_xs[-1] - 2:
                continue
            if bw <= max_single_fret_w:
                x_boxes.append((x, x + bw))
            else:
                # Split wide slurred/clustered blob using column ink density inside the core band
                col_ink = np.sum(core_strip[:, x : x + bw] > 0, axis=0)
                in_seg = False
                seg_start = 0
                raw_segs: List[Tuple[int, int]] = []
                for ci, val in enumerate(col_ink):
                    if val > 0 and not in_seg:
                        in_seg = True
                        seg_start = ci
                    elif val == 0 and in_seg:
                        in_seg = False
                        raw_segs.append((seg_start, ci))
                if in_seg:
                    raw_segs.append((seg_start, bw))
                # Merge pairs of digits separated by <= merge_w pixels (e.g. '1' + '3')
                grouped: List[List[int]] = []
                for s0, s1 in raw_segs:
                    if grouped and (s0 - grouped[-1][1]) <= merge_w and (s1 - grouped[-1][0]) <= max_single_fret_w:
                        grouped[-1][1] = s1
                    else:
                        grouped.append([s0, s1])
                for g0, g1 in grouped:
                    if (g1 - g0) >= min_w and (g1 - g0) <= max_single_fret_w:
                        x_boxes.append((x + g0, x + g1))

        for x0_b, x1_b in x_boxes:
            patch_raw = strip[:, x0_b:x1_b]
            ys_nz, xs_nz = np.where(patch_raw > 0)
            if len(ys_nz) < max(9, int(spacing * 0.75)):
                continue
            rx0 = x0_b + int(xs_nz.min())
            rx1 = x0_b + int(xs_nz.max()) + 1
            ry0 = y_lo + int(ys_nz.min())
            ry1 = y_lo + int(ys_nz.max()) + 1
            rbw = rx1 - rx0
            rbh = ry1 - ry0
            if rbh < min_h or rbh > max_h or rbw < min_w or rbw > max_single_fret_w:
                continue
            # Reject pure flat horizontal whole/half-rest bars
            fill_ratio = float(len(ys_nz)) / max(1.0, float(rbw * rbh))
            if (rbw > rbh * 2.4 and rbh < spacing * 0.52) or (
                rbw >= rbh * 1.8 and rbh < spacing * 0.55 and fill_ratio > 0.72
            ):
                continue

            cx = 0.5 * (rx0 + rx1)
            cy = 0.5 * (ry0 + ry1)
            if cx < bar_xs[0] + 4 or cx > bar_xs[-1] - 2:
                continue

            # Reject tiny measure numbers sitting right next to a barline on String 1
            if string_num == 1 and rbh < spacing * 0.62:
                if any(0 <= (cx - bx) <= spacing * 1.15 for bx in bar_xs):
                    continue

            bar_idx = 0
            for bi in range(n_bars):
                if bar_xs[bi] <= cx <= bar_xs[bi + 1]:
                    bar_idx = bi
                    break
            b_span = max(1.0, float(bar_xs[bar_idx + 1] - bar_xs[bar_idx]))
            rel_x = float(np.clip((cx - bar_xs[bar_idx]) / b_span, 0.0, 1.0))

            # Clean upscaled 84x56 crop restricted tightly to this string strip so adjacent strings never bleed in.
            # Upscaling small ~11x16px glyphs (especially narrow 'X' dead-notes) to ~30x44px ensures they span
            # multiple 14x14 Qwen2.5-VL vision patches cleanly instead of shrinking below one patch.
            pad_x = max(3, int(spacing * 0.24))
            cx0, cx1 = max(0, rx0 - pad_x), min(w, rx1 + pad_x)
            cy0, cy1 = max(y_lo, ry0 - 2), min(y_hi, ry1 + 2)
            crop_gray = clean_crop_gray[cy0:cy1, cx0:cx1].astype(np.float32)
            # Crisp contrast stretch: push paper >= 215 to pure white and darken faded/colored ink
            p_lo = float(np.percentile(crop_gray, 5))
            if p_lo < 205.0:
                crop_gray = np.clip((crop_gray - p_lo) * (255.0 / max(215.0 - p_lo, 20.0)), 0.0, 255.0)
            pil_crop = Image.fromarray(crop_gray.astype(np.uint8), mode="L").convert("RGB")
            canvas_w, canvas_h = 84, 56
            target_w, target_h = canvas_w - 14, canvas_h - 12
            scale = min(target_w / max(1, pil_crop.width), target_h / max(1, pil_crop.height), 3.0)
            new_w = max(1, int(round(pil_crop.width * scale)))
            new_h = max(1, int(round(pil_crop.height * scale)))
            pil_crop = pil_crop.resize((new_w, new_h), Image.Resampling.BICUBIC)
            box_img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
            box_img.paste(pil_crop, ((canvas_w - new_w) // 2, (canvas_h - new_h) // 2))

            tokens.append(
                DetectedNoteToken(
                    bar_idx=bar_idx,
                    string_num=string_num,
                    cx=cx,
                    cy=cy,
                    rel_x=rel_x,
                    crop=box_img,
                )
            )

    tokens.sort(key=lambda t: (t.bar_idx, t.cx, t.string_num))
    return n_bars, tokens


def _parse_single_fret_answer(ans: str) -> Optional[int]:
    """Parse VLM 1-token digit answer ('13', '0', 'x'/'X', 'none') -> int 0..24, -1 for 'x', or None."""
    s = ans.strip().lower()
    if not s or "none" in s or "blank" in s or "empty" in s or "rest" in s:
        return None
    if s in ("x", "×", "dead", "mute", "muted") or re.search(r"\bx\b", s) or s.startswith(("x", "×")):
        return -1
    m = re.search(r"\b(\d{1,2})\b", s)
    if m:
        val = int(m.group(1))
        if 0 <= val <= 24:
            return val
    return None


def _tokens_to_quantized_measures(n_bars: int, tokens: List[DetectedNoteToken]) -> List[List[Dict[str, Any]]]:
    """Group recognized note tokens by bar & chord-column, quantizing cleanly into legal 4/4 beats."""
    bars_tokens: List[List[DetectedNoteToken]] = [[] for _ in range(max(1, n_bars))]
    for tok in tokens:
        if tok.fret is not None and 0 <= tok.bar_idx < len(bars_tokens):
            bars_tokens[tok.bar_idx].append(tok)

    measures: List[List[Dict[str, Any]]] = []
    for b_toks in bars_tokens:
        if not b_toks:
            measures.append([{"d": 1, "r": True, "n": []}])
            continue

        # Cluster vertically stacked notes within ~3.5% of bar width into chords
        b_toks.sort(key=lambda t: (t.rel_x, t.string_num))
        chords: List[Tuple[float, List[Tuple[int, int]]]] = []
        for tok in b_toks:
            assert tok.fret is not None
            if chords and abs(tok.rel_x - chords[-1][0]) < 0.038:
                if all(st != tok.string_num for st, _ in chords[-1][1]):
                    chords[-1][1].append((tok.string_num, tok.fret))
            else:
                chords.append((tok.rel_x, [(tok.string_num, tok.fret)]))

        # Quantize chord onset positions onto a 16-slot (16th-note) 4/4 grid
        grid: Dict[int, List[Tuple[int, int]]] = {}
        for rx, notes in chords:
            slot = int(np.clip(round(rx * 16.0), 0, 15))
            # If slot occupied, nudge to next free slot
            while slot in grid and slot < 15:
                slot += 1
            if slot not in grid:
                grid[slot] = notes

        # Convert occupied 16th-note slots into exact legal GP5 beat durations summing to 16 sixteenths (= 4.0 quarters)
        def _emit_slots(n_slots: int, notes: Optional[List[Tuple[int, int]]]) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            rem = n_slots
            first = True
            for sz, denom in ((16, 1), (8, 2), (4, 4), (2, 8), (1, 16)):
                while rem >= sz:
                    if first and notes:
                        out.append({"d": denom, "r": False, "n": notes})
                        first = False
                    else:
                        out.append({"d": denom, "r": True, "n": []})
                    rem -= sz
            return out

        beats: List[Dict[str, Any]] = []
        sorted_slots = sorted(grid.keys())
        cur = 0
        for idx_s, s_pos in enumerate(sorted_slots):
            if s_pos > cur:
                beats.extend(_emit_slots(s_pos - cur, None))
            next_pos = sorted_slots[idx_s + 1] if idx_s + 1 < len(sorted_slots) else 16
            span = max(1, next_pos - s_pos)
            beats.extend(_emit_slots(span, grid[s_pos]))
            cur = next_pos

        measures.append(beats if beats else [{"d": 1, "r": True, "n": []}])
    return measures


class LocalQwenTABRecognizer:
    """Hybrid OpenCV Geometry + Batched Qwen2.5-VL-3B-Instruct 4-bit Digit OCR."""

    def __init__(self, model_id: str = DEFAULT_VLM_MODEL_ID, hf_endpoint: Optional[str] = None):
        self.model_id = model_id
        self.hf_endpoint = hf_endpoint
        self.plan = detect_vlm_hardware_plan(model_id)
        self.model = None
        self.processor = None

    def load(self) -> VLMHardwarePlan:
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        LOCAL_HF_CACHE.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        if self.hf_endpoint:
            os.environ.setdefault("HF_ENDPOINT", self.hf_endpoint)

        load_kwargs: Dict[str, Any] = {
            "cache_dir": str(LOCAL_HF_CACHE),
            "low_cpu_mem_usage": True,
        }
        if self.plan.use_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
            load_kwargs["device_map"] = {"": 0}
        elif self.plan.device.startswith("cuda"):
            load_kwargs["torch_dtype"] = torch.bfloat16 if self.plan.dtype_str == "bfloat16" else torch.float16
            load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs["torch_dtype"] = torch.float32

        if LOCAL_VLM_DIR.exists() and (LOCAL_VLM_DIR / "model.safetensors.index.json").exists():
            source_id = str(LOCAL_VLM_DIR)
            self.processor = AutoProcessor.from_pretrained(source_id, local_files_only=True)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                source_id, local_files_only=True, **load_kwargs
            )
        else:
            self.processor = AutoProcessor.from_pretrained(self.model_id, cache_dir=str(LOCAL_HF_CACHE))
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.model_id, **load_kwargs)

        # Left-padding is required for batched autoregressive decoding
        self.processor.tokenizer.padding_side = "left"
        self.model.eval()
        return self.plan

    def recognize_tab_image(self, img_path: Path, batch_size: int = 16) -> Tuple[List[List[Dict[str, Any]]], str]:
        import torch

        if self.model is None or self.processor is None:
            raise RuntimeError("VLM 模型尚未加载")

        n_bars, tokens = extract_note_tokens_with_opencv(img_path)
        if not tokens:
            return [[{"d": 1, "r": True, "n": []}] for _ in range(n_bars)], "no_tokens"

        digit_prompt = (
            "What guitar TAB fret number (0 to 24) or muted dead-note cross 'X' is shown in this image? "
            "Reply with ONLY the characters you see (for example: 0, 7, 13, 14, 15, or X)."
        )
        target_dev = next(self.model.parameters()).device
        raw_answers: List[str] = []

        for s_idx in range(0, len(tokens), batch_size):
            batch_toks = tokens[s_idx : s_idx + batch_size]
            texts = []
            images = []
            for tok in batch_toks:
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": tok.crop},
                            {"type": "text", "text": digit_prompt},
                        ],
                    }
                ]
                texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                images.append(tok.crop)

            inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
            inputs = {k: v.to(target_dev) if hasattr(v, "to") else v for k, v in inputs.items()}

            with torch.no_grad():
                gen_ids = self.model.generate(**inputs, max_new_tokens=5, do_sample=False)

            in_len = inputs["input_ids"].shape[1]
            decoded_list = self.processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
            for tok, ans in zip(batch_toks, decoded_list):
                tok.fret = _parse_single_fret_answer(ans)
                raw_answers.append(f"B{tok.bar_idx+1}:S{tok.string_num}={ans.strip()}")

            del inputs, gen_ids

        measures = _tokens_to_quantized_measures(n_bars, tokens)
        return measures, " ".join(raw_answers)

    def unload(self) -> None:
        import torch

        del self.model, self.processor
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _select_midi_instrument(analysis: Dict[str, Any]) -> int:
    segs = analysis.get("segments", [])
    if not segs:
        return 27
    voicing = segs[0].get("signal_chain", {}).get("amp", {}).get("voicing", "american_clean")
    if voicing in ("modern_high_gain", "fuzz_stack"):
        return 30
    if voicing in ("british_crunch", "british_chime"):
        return 29
    return 27


def build_gp5_from_measures(
    output_gp5: Path,
    title: str,
    artist: str,
    bpm: float,
    midi_instrument: int,
    measures_with_markers: List[Tuple[List[Dict[str, Any]], Optional[str]]],
) -> Path:
    """Write a 100% Guitar-Pro-5-compliant .gp5 file and verify via PyGuitarPro round-trip parse."""
    song = gp.Song()
    song.title = title[:80]
    song.artist = artist[:60]
    song.subtitle = "Generated by ToneCraft Hybrid OpenCV + Local Qwen2.5-VL-3B"
    song.tempo = max(40, min(240, int(round(bpm))))

    track = song.tracks[0]
    track.name = "Electric Guitar"
    track.channel.instrument = midi_instrument
    track.strings = [
        gp.GuitarString(1, 64),
        gp.GuitarString(2, 59),
        gp.GuitarString(3, 55),
        gp.GuitarString(4, 50),
        gp.GuitarString(5, 45),
        gp.GuitarString(6, 40),
    ]

    song.measureHeaders = []
    track.measures = []

    for idx, (beats_spec, marker_text) in enumerate(measures_with_markers, start=1):
        header = gp.MeasureHeader(number=idx, start=gp.Duration.quarterTime * 4 * (idx - 1))
        header.timeSignature = gp.TimeSignature(numerator=4, denominator=gp.Duration(value=4))
        if marker_text:
            header.marker = gp.Marker(title=marker_text[:48], color=gp.Color(217, 154, 78))
        song.measureHeaders.append(header)

        measure = gp.Measure(track, header)
        voice = measure.voices[0]
        voice.beats = []

        for b_spec in beats_spec:
            beat = gp.Beat(voice)
            beat.duration = gp.Duration(value=int(b_spec["d"]))
            if b_spec["r"] or not b_spec["n"]:
                beat.status = gp.BeatStatus.rest
            else:
                beat.status = gp.BeatStatus.normal
                for st, fr in b_spec["n"]:
                    note = gp.Note(beat)
                    note.string = int(st)
                    if fr < 0:
                        note.value = 0
                        note.type = gp.NoteType.dead
                    else:
                        note.value = int(fr)
                        note.type = gp.NoteType.normal
                    note.velocity = 95
                    beat.notes.append(note)
            voice.beats.append(beat)

        track.measures.append(measure)

    output_gp5.parent.mkdir(parents=True, exist_ok=True)
    gp.write(song, str(output_gp5), encoding="utf-8")

    verified = gp.parse(str(output_gp5), encoding="utf-8")
    if len(verified.measureHeaders) != len(measures_with_markers):
        raise RuntimeError("GP5 往返校验小节数量不一致")
    return output_gp5


def export_tab_to_gp5(
    out_dir: Path,
    max_pages: Optional[int] = None,
    model_id: str = DEFAULT_VLM_MODEL_ID,
    force: bool = False,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Run Hybrid OpenCV Geometry + Local Qwen2.5-VL-3B (4-bit NF4) to export verified .gp5.

    When max_pages is None or <= 0, all TAB pages in the song are processed.
    progress_cb(page_idx, total_pages, message) is invoked after model load (page_idx=0)
    and after each processed page.
    """
    analysis_path = out_dir / "analysis_result.json"
    tab_path = out_dir / "tab_timeline.json"
    if not analysis_path.exists() or not tab_path.exists():
        raise FileNotFoundError("该曲目缺少分析结果或同步六线谱数据")

    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    tab_data = json.loads(tab_path.read_text(encoding="utf-8"))
    pages = tab_data.get("pages", [])
    if not pages:
        raise ValueError("该曲目未检出六线谱页面")

    if max_pages is None or max_pages <= 0:
        target_pages = pages
    else:
        target_pages = pages[: max(1, min(len(pages), int(max_pages)))]
    total_target = len(target_pages)

    gp5_path = out_dir / "guitar_tab.gp5"
    meta_path = out_dir / "guitar_tab_gp5.meta.json"
    if gp5_path.exists() and meta_path.exists() and not force:
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(cached.get("pages_processed", 0)) >= total_target:
            if progress_cb:
                progress_cb(total_target, total_target, f"已命中缓存 GP5（{cached.get('measures_exported', 0)} 小节）")
            return cached

    segments = analysis.get("segments", [])
    title = Path(analysis["source_file"]).stem
    artist = str(analysis.get("genre_style_name", "ToneCraft"))
    bpm = float(analysis.get("bpm", 120.0))
    midi_inst = _select_midi_instrument(analysis)

    t0 = time.perf_counter()
    recognizer = LocalQwenTABRecognizer(model_id=model_id)
    measures_with_markers: List[Tuple[List[Dict[str, Any]], Optional[str]]] = []
    total_notes = 0
    per_page_log: List[Dict[str, Any]] = []
    peak_vram_mb = 0.0

    try:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)
        except Exception:
            pass

        plan = recognizer.load()
        if progress_cb:
            progress_cb(
                0,
                total_target,
                f"模型已就绪 ({plan.dtype_str})，开始识别 {total_target}/{len(pages)} 页六线谱...",
            )

        last_seg_id: Optional[str] = None
        for page_idx, p in enumerate(target_pages, start=1):
            img_file = Path(p["image_path"])
            if not img_file.exists():
                if progress_cb:
                    progress_cb(page_idx, total_target, f"跳过缺失页面 {p.get('page_id', page_idx)}")
                continue
            p_t0 = time.perf_counter()
            page_measures, _raw = recognizer.recognize_tab_image(img_file)
            p_elapsed = round(time.perf_counter() - p_t0, 2)

            mid_t = 0.5 * (float(p["start_sec"]) + float(p["end_sec"]))
            seg = next(
                (s for s in segments if float(s["start_sec"]) <= mid_t <= float(s["end_sec"])),
                segments[0] if segments else None,
            )
            seg_id = seg["segment_id"] if seg else None
            marker = None
            if seg and seg_id != last_seg_id:
                marker = f"{seg['segment_id']} {seg['matched_anchor_name'][:20]}"
                last_seg_id = seg_id

            p_notes = 0
            for m_idx, m_beats in enumerate(page_measures):
                p_notes += sum(len(b["n"]) for b in m_beats if not b["r"])
                measures_with_markers.append((m_beats, marker if m_idx == 0 else None))
            total_notes += p_notes
            per_page_log.append(
                {
                    "page_id": p["page_id"],
                    "measures": len(page_measures),
                    "notes": p_notes,
                    "elapsed_sec": p_elapsed,
                }
            )
            if progress_cb:
                progress_cb(
                    page_idx,
                    total_target,
                    f"已识别第 {page_idx}/{total_target} 页 ({p['page_id']}) · {len(page_measures)} 小节 / {p_notes} 音符 ({p_elapsed}s)",
                )

        try:
            import torch

            if torch.cuda.is_available():
                peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        except Exception:
            pass
    finally:
        recognizer.unload()

    if not measures_with_markers:
        measures_with_markers = [([{"d": 1, "r": True, "n": []}], "Intro")]

    build_gp5_from_measures(
        output_gp5=gp5_path,
        title=title,
        artist=artist,
        bpm=bpm,
        midi_instrument=midi_inst,
        measures_with_markers=measures_with_markers,
    )

    after_vram_mb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            after_vram_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
    except Exception:
        pass

    summary = {
        "gp5_path": str(gp5_path),
        "gp5_size_bytes": gp5_path.stat().st_size,
        "model_id": plan.model_id,
        "quantization": plan.dtype_str,
        "gpu_name": plan.gpu_name,
        "pages_processed": len(per_page_log),
        "total_pages_in_song": len(pages),
        "measures_exported": len(measures_with_markers),
        "notes_recognized": total_notes,
        "peak_vram_mb": peak_vram_mb,
        "vram_after_unload_mb": after_vram_mb,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "per_page": per_page_log,
    }
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
