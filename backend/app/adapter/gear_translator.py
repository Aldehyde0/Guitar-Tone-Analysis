from __future__ import annotations

from typing import List

from app.schemas.tone import GearAdaptedAdvice, GearProfile, SignalChainRecipe

_PICKUP_ZH = {
    "neck": "琴颈档（最圆润温暖）",
    "neck_middle": "琴颈+中间档（清亮玻璃感）",
    "middle": "中间档（均衡清脆）",
    "bridge_middle": "琴桥+中间档（清脆带降噪）",
    "bridge": "琴桥档（最具冲击力与穿透力）",
}


def translate_recipe_to_gear(
    recipe: SignalChainRecipe,
    gear: GearProfile,
) -> GearAdaptedAdvice:
    """Translate a canonical guitar signal chain recipe into concrete advice for the user's gear."""
    knob_adjustments: List[str] = []
    substitution_tips: List[str] = []

    target_pos = recipe.guitar.pickup_position
    is_high_gain = recipe.amp.gain >= 6.0 or recipe.amp.voicing in ("modern_high_gain", "fuzz_stack")

    # 1. Pickup Configuration Compensation (SSS / HSS / HH / P90)
    if gear.guitar_pickup_config == "SSS":
        if is_high_gain:
            pickup_tip = (
                "你使用的是全单线圈（SSS）：建议切到「琴桥+中间 2 档」抑噪，或切琴桥档并把吉他 Tone 旋钮收到 7 左右。"
            )
            knob_adjustments.append("单线圈输出功率低于双线圈：音箱/模块 Gain 建议额外 +1.0~1.5")
            knob_adjustments.append("单线圈高频偏尖：Treble 建议比标准方案 -1.0，Bass 适当 +0.5 补厚度")
        else:
            pickup_tip = f"你的 SSS 单线圈非常适合本段音色！建议切到「{_PICKUP_ZH[target_pos]}」，吉他音量 {recipe.guitar.volume:.0f}、Tone {recipe.guitar.tone:.0f}。"
    elif gear.guitar_pickup_config == "HH":
        if not is_high_gain and target_pos in ("neck_middle", "bridge_middle"):
            pickup_tip = (
                "你使用的是双双线圈（HH）：如果琴支持切单（Coil Split），建议拉开切单切到中间档；不支持切单则用中间档并把吉他音量微收到 8。"
            )
            knob_adjustments.append("双线圈中低频更厚：Bass 建议 -1.0，Treble 适当 +1.0 还原清亮感")
        else:
            hh_pos = "琴桥双线圈" if "bridge" in target_pos else "琴颈双线圈"
            pickup_tip = f"你的 HH 双线圈很契合本段！建议切到「{hh_pos}」，吉他音量 {recipe.guitar.volume:.0f}、Tone {recipe.guitar.tone:.0f}。"
            if not is_high_gain:
                knob_adjustments.append("双线圈输出较大：音箱 Gain 可比标准方案 -0.5~1.0 防止提早破音")
    elif gear.guitar_pickup_config == "HSS":
        if is_high_gain or target_pos == "bridge":
            pickup_tip = f"你的 HSS 配置很全能：本段直接切到「琴桥双线圈档」，音量 {recipe.guitar.volume:.0f}、Tone {recipe.guitar.tone:.0f}。"
        elif target_pos == "bridge_middle":
            pickup_tip = f"你的 HSS 可切到「2 档（琴桥切单 + 中间单线圈，清脆降噪）」，音量 {recipe.guitar.volume:.0f}、Tone {recipe.guitar.tone:.0f}。"
        else:
            pickup_tip = f"本段利用你 HSS 的前部单线圈：切到「{_PICKUP_ZH[target_pos]}」，音量 {recipe.guitar.volume:.0f}、Tone {recipe.guitar.tone:.0f}。"
    else:  # P90
        pickup_tip = f"你使用的是 P90 拾音器（中频突出、颗粒感强）：建议切到「{_PICKUP_ZH[target_pos]}」，注意控制底噪。"
        knob_adjustments.append("P90 自带厚实中频：音箱 Mid 可微降 -0.5~1.0 保持清晰度")

    # 2. Gear-Type Mapping & Graceful Degradation
    if gear.gear_type == "practice_amp":
        if recipe.compressor.enabled:
            substitution_tips.append(
                "入门练习音箱通常没有独立压缩旋钮：练琴时注意控制右手拨弦力度均匀（轻扫稳定），或外接一块入门压缩单块。"
            )
        if recipe.boost.enabled:
            substitution_tips.append(
                "若练习音箱没有独立 Boost：可切到音箱 Overdrive/Crunch 通道，把吉他音量旋钮当“手动 Boost”（主歌拧到 7，本段拧满 10），并适当把音箱 Bass 拧小 1 格模拟推子低切。"
            )
        if recipe.delay.enabled:
            substitution_tips.append(
                f"若音箱无 Delay 模块：可先用音箱自带 Reverb 略微加大（至 {min(6.0, recipe.reverb.mix + 1.5):.1f}）过渡，待购入综合效果器后补上约 {recipe.delay.time_ms or 380:.0f}ms 延迟。"
            )
    elif gear.gear_type == "entry_multi_fx":
        model_label = gear.gear_model_hint or "入门综合效果器（如 NUX / Mooer / Valeton）"
        blocks = []
        if recipe.compressor.enabled:
            blocks.append(f"COMP（开启，强度 {recipe.compressor.amount:.1f}）")
        if recipe.boost.enabled:
            od_name = "TS808/Green OD" if recipe.boost.type == "mid_boost_ts" else "Klon/Clean Boost"
            blocks.append(f"OD/DIST 选 {od_name}（Drive {recipe.boost.drive:.1f} / Tone {recipe.boost.tone:.1f} / Level {recipe.boost.level:.1f}）")
        blocks.append(
            f"AMP 选 {recipe.amp.voicing} 对应箱头 + 匹配箱体 IR（Gain {recipe.amp.gain:.1f} / B {recipe.amp.bass:.1f} / M {recipe.amp.mid:.1f} / T {recipe.amp.treble:.1f}）"
        )
        if recipe.modulation.enabled and recipe.modulation.type:
            blocks.append(f"MOD 选 {recipe.modulation.type.upper()}（深度 {recipe.modulation.depth:.1f}）")
        if recipe.delay.enabled:
            blocks.append(f"DLY（约 {recipe.delay.time_ms or 380:.0f}ms / Mix {recipe.delay.mix:.1f}）")
        if recipe.reverb.enabled:
            blocks.append(f"RVB 选 {recipe.reverb.type}（Mix {recipe.reverb.mix:.1f}）")
        substitution_tips.append(f"{model_label} 推荐模块串联顺序：{' → '.join(blocks)}。")
    elif gear.gear_type == "amp_sim":
        substitution_tips.append(
            "软效果器用户请注意：先确认声卡输入增益（Input Gain）刚好不红灯，再按效果链依次加载前级踏板 → 箱头 → 箱体 IR → 周边。"
        )
    else:  # pedalboard
        substitution_tips.append(
            "实体单块串联顺序参考：吉他 → 压缩 → Boost/过载 → 音箱前级 →（FX Loop 或后端）调制 → 延迟 → 混响。"
        )

    # 3. Concise beginner summary
    parts = [
        f"箱头走 {recipe.amp.voicing} 风格（Gain {recipe.amp.gain:.1f}，低/中/高 {recipe.amp.bass:.1f}/{recipe.amp.mid:.1f}/{recipe.amp.treble:.1f}）",
        f"{'开启' if recipe.boost.enabled else '关闭'}前级 Boost",
        f"{'开启' if recipe.compressor.enabled else '关闭'}压缩",
    ]
    if recipe.delay.enabled and recipe.delay.time_ms:
        parts.append(f"带约 {recipe.delay.time_ms:.0f}ms 延迟")
    if recipe.reverb.enabled:
        parts.append(f"{recipe.reverb.type} 混响 {recipe.reverb.mix:.1f}")
    summary_zh = "；".join(parts) + "。"

    return GearAdaptedAdvice(
        pickup_tip=pickup_tip,
        knob_adjustments=knob_adjustments,
        substitution_tips=substitution_tips,
        summary_zh=summary_zh,
    )
