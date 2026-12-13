from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.pipeline import analyze_song
from app.schemas.tone import GearProfile
from app.visualization.diagnostic_plot import save_diagnostic_plot


def main() -> None:
    t0 = time.perf_counter()
    data_dir = BACKEND_ROOT / "data"
    items = json.loads((PROJECT_ROOT / "test" / "eight_styles" / "manifest.json").read_text(encoding="utf-8"))
    gear = GearProfile(guitar_pickup_config="HSS", gear_type="entry_multi_fx", gear_model_hint="NUX MG-300")
    for idx, item in enumerate(items, 1):
        mp4 = Path(item["path"])
        if not mp4.exists():
            continue
        out_dir = data_dir / "outputs" / "eight_styles" / item["style_id"] / mp4.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        res, diag = analyze_song(mp4, gear, data_dir, skip_separation=False)
        payload = res.model_dump()
        payload["genre_style_id"] = item["style_id"]
        payload["genre_style_name"] = item["style_name_zh"]
        (out_dir / "analysis_result.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_diagnostic_plot(res, diag, out_dir / "diagnostic_plot.png")
        summary = " / ".join(s.matched_anchor_id[:16] for s in res.segments[:3])
        print(f"[{idx:02d}/{len(items)}] {item['style_id']} | {mp4.stem[:26]} -> {summary}", flush=True)
    print(f"Refreshed {len(items)} songs in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
