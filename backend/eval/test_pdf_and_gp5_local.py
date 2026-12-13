from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.video.tab_pdf_exporter import export_tab_pdf
from app.video.tab_to_gp5 import detect_vlm_hardware_plan, export_tab_to_gp5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pdf", "gp5", "both"], default="both")
    parser.add_argument("--max-pages", type=int, default=4)
    args = parser.parse_args()

    out_root = BACKEND_ROOT / "data" / "outputs" / "eight_styles"
    bocchi_dir = next(p.parent for p in out_root.rglob("analysis_result.json") if "02_01_BV1YT411C7ik" in str(p.parent))
    kai_dir = next(p.parent for p in out_root.rglob("analysis_result.json") if "20_21. 櫂" in str(p.parent))

    if args.mode in ("pdf", "both"):
        print("=== Phase 1: Testing Denoised A4 Printable PDF Export ===")
        for label, d in [("星座になれたら (白底36页)", bocchi_dir), ("櫂 (黑底反转49页)", kai_dir)]:
            t0 = time.perf_counter()
            pdf = export_tab_pdf(d, force=True)
            print(f"  [PASS] {label} -> {pdf} ({pdf.stat().st_size / 1024:.1f} KB in {time.perf_counter() - t0:.2f}s)")

    if args.mode in ("gp5", "both"):
        print("\n=== Phase 2: Testing Local Qwen2.5-VL-3B-Instruct -> Guitar Pro (.gp5) ===")
        plan = detect_vlm_hardware_plan()
        print("  Hardware Plan:", plan)
        summary = export_tab_to_gp5(bocchi_dir, max_pages=args.max_pages, force=True)
        print("  [PASS] GP5 Export Summary:")
        print(json.dumps(summary, indent=2, ensure_ascii=False))

        # Inspect first 3 parsed measures from the actual generated .gp5 file!
        import guitarpro as gp

        parsed = gp.parse(summary["gp5_path"], encoding="utf-8")
        print(f"\n  Round-trip GP5 Parse Verified: title='{parsed.title[:36]}', tempo={parsed.tempo} BPM, measures={len(parsed.measureHeaders)}")
        for mi, m in enumerate(parsed.tracks[0].measures[:3], start=1):
            marker = parsed.measureHeaders[mi - 1].marker
            m_tag = f" [Marker: {marker.title}]" if marker else ""
            beats_str = []
            for b in m.voices[0].beats:
                if b.status == gp.BeatStatus.rest:
                    beats_str.append(f"R/{b.duration.value}")
                else:
                    ns = ",".join(f"S{n.string}:{'x' if n.type == gp.NoteType.dead else n.value}" for n in b.notes)
                    beats_str.append(f"({ns})/{b.duration.value}")
            print(f"    Bar {mi:02d}{m_tag}: {' '.join(beats_str[:10])}")


if __name__ == "__main__":
    main()
