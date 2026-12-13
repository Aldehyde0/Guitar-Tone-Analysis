from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Ensure backend root is importable
BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.pipeline import analyze_song
from app.schemas.tone import GearProfile
from app.visualization.diagnostic_plot import save_diagnostic_plot


def _fmt_time(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="电吉他音色分析与调参助手 (Phase 1 可观测 CLI 原型)"
    )
    parser.add_argument("input_file", type=Path, help="输入 MP3 / MP4 / WAV 文件路径")
    parser.add_argument(
        "--pickup",
        choices=["SSS", "HSS", "HH", "P90"],
        default="SSS",
        help="用户电吉他拾音器配置 (默认: SSS)",
    )
    parser.add_argument(
        "--gear",
        choices=["practice_amp", "entry_multi_fx", "amp_sim", "pedalboard"],
        default="entry_multi_fx",
        help="用户效果器/音箱类型 (默认: entry_multi_fx)",
    )
    parser.add_argument(
        "--gear-model",
        type=str,
        default=None,
        help="具体设备型号提示，例如 'NUX MG-300' 或 'Boss Katana'",
    )
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="跳过 Demucs 音轨分离（仅当输入已是纯吉他单轨时使用）",
    )
    parser.add_argument(
        "--force-separate",
        action="store_true",
        help="忽略缓存强制重新运行 Demucs 分离",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="强制指定推理设备 (cuda / cpu)，默认自动检测 CUDA",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出结果 JSON 与诊断 PNG 的目录（默认写入 backend/data/outputs/<filename>/）",
    )
    args = parser.parse_args()

    console = Console()
    data_dir = BACKEND_ROOT / "data"
    gear = GearProfile(
        guitar_pickup_config=args.pickup,
        gear_type=args.gear,
        gear_model_hint=args.gear_model,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]开始解析电吉他音色[/bold cyan]\n"
            f"输入文件: [white]{args.input_file}[/white]\n"
            f"用户设备: [yellow]{gear.guitar_pickup_config}[/yellow] + [yellow]{gear.gear_type}[/yellow]"
            + (f" ({gear.gear_model_hint})" if gear.gear_model_hint else ""),
            border_style="cyan",
        )
    )

    result, diag = analyze_song(
        input_path=args.input_file,
        gear_profile=gear,
        data_dir=data_dir,
        skip_separation=args.skip_separation,
        device=args.device,
        force_separate=args.force_separate,
    )

    out_dir = args.output_dir or (data_dir / "outputs" / args.input_file.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "analysis_result.json"
    png_path = out_dir / "diagnostic_plot.png"

    json_path.write_text(
        json.dumps(result.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_diagnostic_plot(result, diag, png_path)

    # Print global summary
    sep_msg = "已跳过分离（纯吉他输入）"
    if diag.separation_info:
        if diag.separation_info.from_cache:
            sep_msg = "命中本地分离缓存 (0.0s)"
        else:
            sep_msg = f"Demucs ({diag.separation_info.device_used}) 耗时 {diag.separation_info.elapsed_sec:.1f}s"

    console.print(
        f"\n[bold green]解析完成！[/bold green] "
        f"时长: [bold]{result.duration_sec:.1f}s[/bold] | "
        f"BPM: [bold]{result.bpm:.1f}[/bold] | "
        f"调性参考: [bold]{result.key_hint}[/bold] | "
        f"分轨: [bold]{sep_msg}[/bold]\n"
    )

    # Print segment overview table
    table = Table(title="分段音色方案总览", show_lines=True, header_style="bold magenta")
    table.add_column("段落", style="cyan", no_wrap=True)
    table.add_column("时间范围", no_wrap=True)
    table.add_column("识别音色原型 & 织体")
    table.add_column("核心参数 (Gain / B-M-T / Boost / Comp / 周边)")
    table.add_column("关键 DSP 实测指标")

    for seg in result.segments:
        sc = seg.signal_chain
        f = seg.dsp_features
        boost_str = (
            f"[red]开 ({sc.boost.type}, D:{sc.boost.drive}/L:{sc.boost.level})[/red]"
            if sc.boost.enabled
            else "关"
        )
        comp_str = (
            f"[green]开 ({sc.compressor.amount}, {sc.compressor.attack})[/green]"
            if sc.compressor.enabled
            else "关"
        )
        fx_parts = []
        if sc.modulation.enabled and sc.modulation.type:
            fx_parts.append(f"Mod:{sc.modulation.type}")
        if sc.delay.enabled:
            fx_parts.append(f"Dly:{sc.delay.time_ms:.0f}ms({sc.delay.subdivision})")
        if sc.reverb.enabled:
            fx_parts.append(f"Rvb:{sc.reverb.type} {sc.reverb.mix}")
        fx_str = ", ".join(fx_parts) if fx_parts else "干声"

        params_str = (
            f"箱头: {sc.amp.voicing} | Gain: [bold]{sc.amp.gain}[/bold]\n"
            f"EQ(低/中/高): [bold]{sc.amp.bass} / {sc.amp.mid} / {sc.amp.treble}[/bold]\n"
            f"Boost: {boost_str} | 压缩: {comp_str}\n"
            f"周边: {fx_str}"
        )
        metrics_str = (
            f"Gain分: {f.gain_score:.1f}/10 | 对比度: {f.spectral_contrast_midhigh:.1f}dB\n"
            f"Crest: {f.crest_factor_db:.1f}dB | 中频凸起: {f.mid_hump_ratio_db:+.1f}dB\n"
            f"RT60: {f.rt60_proxy_sec:.2f}s | 中位音高: {f.median_f0_hz:.0f}Hz\n"
            f"匹配度: {seg.match_score:.2f}"
        )
        table.add_row(
            seg.segment_id,
            f"{_fmt_time(seg.start_sec)} - {_fmt_time(seg.end_sec)}",
            f"[bold]{seg.matched_anchor_name}[/bold]\n[dim]{seg.playing_texture}[/dim]\n[dim]{' / '.join(seg.style_tags)}[/dim]",
            params_str,
            metrics_str,
        )

    console.print(table)

    # Print beginner-friendly gear-adapted instructions per segment
    console.print("\n[bold cyan]=== 针对你设备的逐段调音指南 ===[/bold cyan]")
    for seg in result.segments:
        sc = seg.signal_chain
        ga = seg.gear_advice
        lines = [
            f"[bold]摘要[/bold]: {ga.summary_zh}",
            f"[bold]拾音器[/bold]: {ga.pickup_tip}",
            f"[bold]Boost 原理[/bold]: {sc.boost.reason}",
            f"[bold]压缩原理[/bold]: {sc.compressor.reason}",
            f"[bold]EQ 原理[/bold]: {sc.amp.eq_reason}",
        ]
        for adj in ga.knob_adjustments:
            lines.append(f"[yellow]• 设备补偿[/yellow]: {adj}")
        for sub in ga.substitution_tips:
            lines.append(f"[green]• 串联/替代建议[/green]: {sub}")
        console.print(
            Panel(
                "\n".join(lines),
                title=f"{seg.segment_id} [{_fmt_time(seg.start_sec)} - {_fmt_time(seg.end_sec)}] {seg.matched_anchor_name}",
                border_style="blue",
            )
        )

    console.print("[bold]输出文件位置：[/bold]")
    console.print(f"  • 结构化 JSON: {json_path}")
    console.print(f"  • 诊断可视化图: {png_path}")
    console.print(f"  • 提取纯吉他轨: {result.guitar_stem_path}")
    console.print(f"  • 消吉他伴奏轨: {result.backing_stem_path}")


if __name__ == "__main__":
    main()
