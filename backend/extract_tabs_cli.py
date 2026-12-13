from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.video.tab_extractor import extract_tab_pages_from_video


def main() -> None:
    parser = argparse.ArgumentParser(description="MP4 六线谱区域自动定位、翻页去重裁剪与音色段落同步 CLI")
    parser.add_argument("video_file", type=Path, help="输入 MP4 视频路径")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录（默认与 analyze_cli.py 共享 backend/data/outputs/<stem>/）",
    )
    args = parser.parse_args()

    console = Console()
    out_dir = args.output_dir or (BACKEND_ROOT / "data" / "outputs" / args.video_file.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Auto-load audio tone segments if analyze_cli.py has already run on this video
    tone_json = out_dir / "analysis_result.json"
    tone_segments = None
    if tone_json.exists():
        try:
            tone_segments = json.loads(tone_json.read_text(encoding="utf-8")).get("segments")
        except Exception:
            tone_segments = None

    console.print(
        Panel.fit(
            f"[bold cyan]开始检测并裁剪 MP4 六线谱[/bold cyan]\n"
            f"视频文件: [white]{args.video_file}[/white]\n"
            f"联动音色分段: [{'green' if tone_segments else 'yellow'}]"
            f"{'已加载 ' + str(len(tone_segments)) + ' 段音色方案' if tone_segments else '未找到（仅输出时间轴谱面）'}[/]",
            border_style="cyan",
        )
    )

    res = extract_tab_pages_from_video(
        video_path=args.video_file,
        output_dir=out_dir,
        tone_segments=tone_segments,
    )

    if not res.has_tab_overlay or res.roi is None:
        console.print("[yellow]未在视频中检测到稳定的六线谱区域。[/yellow]")
        return

    roi = res.roi
    console.print(
        f"\n[bold green]检测成功！[/bold green] 谱面区域 ROI: "
        f"x={roi.x}, y={roi.y}, w={roi.w}, h={roi.h} (原画面 {roi.frame_w}x{roi.frame_h}, "
        f"弦距 {roi.line_spacing_px}px, 置信度 {roi.confidence}) | 共提取 [bold]{len(res.pages)}[/bold] 页独立谱面\n"
    )

    table = Table(title="时间轴同步谱面切片列表（前 15 页）", header_style="bold magenta")
    table.add_column("页码", style="cyan")
    table.add_column("时间范围")
    table.add_column("对应音色段落")
    table.add_column("切片文件")

    for p in res.pages[:15]:
        table.add_row(
            p.page_id,
            f"{int(p.start_sec//60):02d}:{p.start_sec%60:04.1f} - {int(p.end_sec//60):02d}:{p.end_sec%60:04.1f}",
            p.matched_tone_segment or "-",
            Path(p.image_path).name,
        )
    console.print(table)
    console.print(f"\n  • 谱面时间轴 JSON: {out_dir / 'tab_timeline.json'}")
    console.print(f"  • 多页谱面总览图: {res.contact_sheet_path}")


if __name__ == "__main__":
    main()
