from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from app.audio.features import extract_segment_dsp_features
from app.schemas.tone import (
    AmpSettings,
    BoostSettings,
    CompressorSettings,
    DSPFeatures,
    DelaySettings,
    GuitarSettings,
    ModulationSettings,
    ReverbSettings,
    SignalChainRecipe,
)


def synthesize_clean_di_guitar(sr: int = 44100, duration_sec: float = 6.0, seed: int = 42) -> np.ndarray:
    """
    Generate a realistic stereo clean DI electric guitar reference passage
    combining arpeggiated notes + rhythmic chords via Karplus-Strong physical modeling
    with magnetic-pickup brightness shaping.
    """
    rng = np.random.default_rng(seed)
    n_total = int(sr * duration_sec)
    y = np.zeros(n_total, dtype=np.float32)

    def pluck(freq_hz: float, dur_s: float, amp: float, brightness: float = 0.994) -> np.ndarray:
        n_samp = int(sr * dur_s)
        delay = max(2, int(round(sr / freq_hz)))
        # Pick excitation noise shaped softly
        buf = rng.uniform(-1.0, 1.0, delay).astype(np.float32)
        buf -= np.mean(buf)
        # Mild low-pass on initial pluck so it sounds like a pick on steel strings
        buf = np.convolve(buf, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        out = np.zeros(n_samp, dtype=np.float32)
        idx = 0
        for i in range(n_samp):
            val = buf[idx]
            out[i] = val
            nxt = buf[(idx + 1) % delay]
            buf[idx] = brightness * 0.5 * (val + nxt)
            idx = (idx + 1) % delay
        # Subtle magnetic pickup body resonance & gentle fade-out
        fade = int(min(sr * 0.03, n_samp // 4))
        if fade > 1:
            out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return out * amp

    # Event timeline: arpeggio (0-2.5s) + strummed power/triad chords (2.5-5.8s)
    events = [
        # Em9 arpeggio
        (0.05, 82.41, 1.2, 0.45),
        (0.30, 123.47, 1.0, 0.40),
        (0.55, 164.81, 1.0, 0.42),
        (0.80, 196.00, 1.0, 0.38),
        (1.05, 246.94, 1.0, 0.40),
        (1.30, 329.63, 1.1, 0.36),
        (1.65, 293.66, 0.9, 0.38),
        (1.95, 246.94, 0.9, 0.40),
        # Strummed Em5 / G / D chords (slightly staggered strum offsets)
        (2.50, 82.41, 0.95, 0.52),
        (2.515, 123.47, 0.95, 0.46),
        (2.53, 164.81, 0.95, 0.42),
        (3.10, 82.41, 0.55, 0.48),
        (3.115, 123.47, 0.55, 0.44),
        (3.55, 98.00, 1.0, 0.50),
        (3.565, 146.83, 1.0, 0.45),
        (3.58, 196.00, 1.0, 0.42),
        (4.30, 146.83, 1.2, 0.48),
        (4.315, 220.00, 1.2, 0.45),
        (4.33, 293.66, 1.2, 0.42),
        (4.345, 369.99, 1.2, 0.36),
    ]

    for start_s, freq, dur_s, amp in events:
        s = int(start_s * sr)
        note = pluck(freq, dur_s, amp)
        e = min(n_total, s + len(note))
        y[s:e] += note[: e - s]

    peak = float(np.max(np.abs(y))) + 1e-8
    y = (y / peak * 0.72).astype(np.float32)
    return np.stack([y, y], axis=0)


@dataclass
class ToneArchetypeDef:
    anchor_id: str
    name_zh: str
    style_tags: List[str]
    recipe: SignalChainRecipe
    render_cfg: Dict[str, Any]


def get_builtin_archetypes() -> List[ToneArchetypeDef]:
    """20 curated classic electric guitar archetypes with verifiable pedalboard render configs."""
    return [
        ToneArchetypeDef(
            anchor_id="fender_glassy_clean",
            name_zh="美式清音 · 玻璃感分解",
            style_tags=["华语流行", "民谣摇滚", "清音分解"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck_middle", volume=10, tone=8.5),
                compressor=CompressorSettings(enabled=True, amount=3.5, attack="medium", reason="轻度压缩平滑分解拨弦力度"),
                boost=BoostSettings(enabled=False, reason="纯清音段落无需前级推子"),
                amp=AmpSettings(voicing="american_clean", gain=2.2, bass=5.0, mid=4.5, treble=7.0, presence=6.0, eq_reason="经典美式清音略收中频、保留清亮高频"),
                modulation=ModulationSettings(enabled=False, reason="未检测到明显调制"),
                delay=DelaySettings(enabled=False, reason="未检测到明显回声延迟"),
                reverb=ReverbSettings(enabled=True, type="spring", decay=3.5, mix=3.2, reason="自然弹簧混响增加空气感"),
            ),
            render_cfg={"comp_db": -16, "comp_ratio": 3.0, "drive_db": 2.0, "bass_db": 0.0, "mid_db": -2.5, "treble_db": 3.5, "cab_lp": 5200, "reverb": 0.22},
        ),
        ToneArchetypeDef(
            anchor_id="funk_tight_comp_clean",
            name_zh="Funk 紧凑强压缩清音",
            style_tags=["Funk", "流行律动", "日系 City Pop"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge_middle", volume=10, tone=9.0),
                compressor=CompressorSettings(enabled=True, amount=7.5, attack="fast", reason="强压缩压平切音瞬态，制造颗粒弹跳感"),
                boost=BoostSettings(enabled=False, reason="保持高动态余量清音，不加过载"),
                amp=AmpSettings(voicing="american_clean", gain=1.8, bass=4.0, mid=5.5, treble=7.5, presence=7.0, eq_reason="收紧低频避免浑浊，突出清脆高音切音"),
                modulation=ModulationSettings(enabled=False, reason="保持干脆利落"),
                delay=DelaySettings(enabled=False, reason="切音节奏通常不加长延迟"),
                reverb=ReverbSettings(enabled=True, type="room", decay=1.8, mix=1.5, reason="极短房间混响维持干脆感"),
            ),
            render_cfg={"comp_db": -28, "comp_ratio": 8.0, "drive_db": 0.5, "bass_db": -3.5, "mid_db": 0.5, "treble_db": 4.5, "cab_lp": 5800, "reverb": 0.08},
        ),
        ToneArchetypeDef(
            anchor_id="jazz_warm_neck_clean",
            name_zh="温暖爵士 / Neo-Soul 琴颈清音",
            style_tags=["Jazz", "Neo-Soul", "R&B"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck", volume=9.0, tone=5.5),
                compressor=CompressorSettings(enabled=True, amount=4.0, attack="slow", reason="温和压缩增加和弦延音顺滑度"),
                boost=BoostSettings(enabled=False, reason="追求圆润无毛刺的纯清音"),
                amp=AmpSettings(voicing="jazz_solid_state", gain=1.5, bass=6.0, mid=6.5, treble=3.5, presence=3.0, eq_reason="滚降高频刺耳感，突出温厚中低频"),
                modulation=ModulationSettings(enabled=False, reason="原汁原味温润清音"),
                delay=DelaySettings(enabled=False, reason="以短混响为主"),
                reverb=ReverbSettings(enabled=True, type="room", decay=3.0, mix=2.5, reason="柔和空间感"),
            ),
            render_cfg={"comp_db": -18, "comp_ratio": 3.5, "drive_db": 0.0, "bass_db": 3.0, "mid_db": 2.5, "treble_db": -6.0, "cab_lp": 3200, "reverb": 0.18},
        ),
        ToneArchetypeDef(
            anchor_id="chorus_80s_dream_clean",
            name_zh="80s / 日摇合唱清音",
            style_tags=["80s 流行", "City Pop", "日系摇滚前奏"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck_middle", volume=10, tone=8.0),
                compressor=CompressorSettings(enabled=True, amount=5.0, attack="medium", reason="稳定分解音头让合唱更均匀"),
                boost=BoostSettings(enabled=False, reason="清音基底"),
                amp=AmpSettings(voicing="jazz_solid_state", gain=2.0, bass=4.5, mid=5.0, treble=7.0, presence=6.5, eq_reason="通透明亮，方便合唱声场展开"),
                modulation=ModulationSettings(enabled=True, type="chorus", rate_hz=1.2, depth=6.0, reason="明显立体声宽广度与合唱波动感"),
                delay=DelaySettings(enabled=False, reason="可按需配轻微延迟"),
                reverb=ReverbSettings(enabled=True, type="plate", decay=4.5, mix=3.5, reason="板式混响增强梦幻层次"),
            ),
            render_cfg={"comp_db": -20, "comp_ratio": 4.0, "drive_db": 1.0, "bass_db": -1.0, "mid_db": -1.0, "treble_db": 3.5, "cab_lp": 5600, "chorus": 0.55, "reverb": 0.30},
        ),
        ToneArchetypeDef(
            anchor_id="ambient_dotted8_clean",
            name_zh="氛围附点八分延迟清音",
            style_tags=["后摇", "Worship", "U2 / 英伦氛围"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck_middle", volume=10, tone=8.0),
                compressor=CompressorSettings(enabled=True, amount=4.5, attack="medium", reason="保证延迟回声颗粒清晰均匀"),
                boost=BoostSettings(enabled=False, reason="极轻过载或纯清音"),
                amp=AmpSettings(voicing="british_chime", gain=3.0, bass=4.5, mid=5.5, treble=7.0, presence=6.5, eq_reason="Vox 风格叮当感高频，穿透混响层"),
                modulation=ModulationSettings(enabled=False, reason="由延迟和混响主导空间感"),
                delay=DelaySettings(enabled=True, type="digital", time_ms=375.0, subdivision="dotted_8th", mix=4.5, feedback=4.5, reason="清晰附点八分律动回声"),
                reverb=ReverbSettings(enabled=True, type="hall", decay=6.5, mix=5.0, reason="大空间大厅混响铺底"),
            ),
            render_cfg={"comp_db": -18, "comp_ratio": 3.5, "drive_db": 4.0, "bass_db": -1.5, "mid_db": 0.5, "treble_db": 3.5, "cab_lp": 5400, "delay_s": 0.375, "delay_mix": 0.38, "reverb": 0.48},
        ),
        ToneArchetypeDef(
            anchor_id="jrock_warm_ballad_clean",
            name_zh="日系抒情温暖清音（舒缓民谣摇滚）",
            style_tags=["日系摇滚", "Yorushika / 抒情清音", "温暖分解"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck_middle", volume=9.0, tone=6.5),
                compressor=CompressorSettings(enabled=True, amount=3.5, attack="slow", reason="温和压缩让抒情分解与轻扫更圆润连贯"),
                boost=BoostSettings(enabled=False, reason="舒缓清音段落保持通透柔和，不开推子"),
                amp=AmpSettings(voicing="american_clean", gain=2.2, bass=5.5, mid=5.5, treble=4.8, presence=4.5, eq_reason="柔和滚降高频刺耳感，突出温暖贴耳的中低频"),
                modulation=ModulationSettings(enabled=False, reason="原汁原味的舒缓清音"),
                delay=DelaySettings(enabled=False, reason="以自然温暖混响为主"),
                reverb=ReverbSettings(enabled=True, type="room", decay=3.2, mix=2.8, reason="自然柔和的房间/板式氛围感"),
            ),
            render_cfg={"comp_db": -16, "comp_ratio": 3.0, "drive_db": 1.5, "bass_db": 2.5, "mid_db": 1.0, "treble_db": -4.0, "cab_lp": 3800, "reverb": 0.22},
        ),
        ToneArchetypeDef(
            anchor_id="jrock_mild_overdrive",
            name_zh="日系轻过载 / 舒缓摇滚（Warm OD）",
            style_tags=["日系摇滚", "流行摇滚主歌", "轻过载"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck_middle", volume=9.5, tone=7.5),
                compressor=CompressorSettings(enabled=True, amount=3.0, attack="medium", reason="轻微压缩稳定轻过载的扫弦与分解层次"),
                boost=BoostSettings(enabled=True, type="klon_style", drive=2.5, tone=5.5, level=6.0, reason="透明轻推带来细腻的边缘破音与温暖中频"),
                amp=AmpSettings(voicing="british_chime", gain=4.2, bass=5.0, mid=5.8, treble=5.8, presence=5.2, eq_reason="温润均衡，既有摇滚张力又不显粗犷刺耳"),
                modulation=ModulationSettings(enabled=False, reason="干净直给的日系轻过载质感"),
                delay=DelaySettings(enabled=False, reason="可按需配极轻微氛围延迟"),
                reverb=ReverbSettings(enabled=True, type="room", decay=2.8, mix=2.4, reason="柔和空间混响增加立体感"),
            ),
            render_cfg={"comp_db": -14, "comp_ratio": 2.5, "drive_db": 13.0, "mid_boost_db": 1.5, "bass_db": 1.0, "mid_db": 1.5, "treble_db": -1.5, "cab_lp": 4400, "reverb": 0.20},
        ),
        ToneArchetypeDef(
            anchor_id="blues_edge_of_breakup",
            name_zh="布鲁斯临界破音（Edge of Breakup）",
            style_tags=["Blues", "John Mayer 风", "流行主歌"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck", volume=9.0, tone=7.5),
                compressor=CompressorSettings(enabled=False, reason="保留拨弦轻重动态控制破音程度"),
                boost=BoostSettings(enabled=True, type="klon_style", drive=3.0, tone=6.0, level=6.5, reason="透明轻微过载推箱头，轻弹清音、重弹微破"),
                amp=AmpSettings(voicing="american_clean", gain=4.5, bass=5.5, mid=6.0, treble=6.0, presence=5.0, eq_reason="中频饱满温润，动态响应灵敏"),
                modulation=ModulationSettings(enabled=False, reason="保留原声管箱触感"),
                delay=DelaySettings(enabled=False, reason="仅用自然混响"),
                reverb=ReverbSettings(enabled=True, type="spring", decay=3.5, mix=3.0, reason="经典布鲁斯弹簧混响"),
            ),
            render_cfg={"comp_db": -12, "comp_ratio": 2.0, "drive_db": 10.5, "mid_boost_db": 2.0, "bass_db": 1.0, "mid_db": 2.0, "treble_db": 1.0, "cab_lp": 4800, "reverb": 0.22},
        ),
        ToneArchetypeDef(
            anchor_id="vox_indie_jrock_crunch",
            name_zh="日系摇滚 / 独立摇滚清脆 Crunch",
            style_tags=["日系摇滚", "动漫摇滚", "Indie Rock"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge", volume=10, tone=8.5),
                compressor=CompressorSettings(enabled=False, reason="中度过载已提供足够压缩感"),
                boost=BoostSettings(enabled=True, type="clean_boost", drive=2.0, tone=6.5, level=6.5, reason="轻推增加扫弦颗粒感与穿透力"),
                amp=AmpSettings(voicing="british_chime", gain=5.2, bass=4.0, mid=6.0, treble=7.5, presence=7.0, eq_reason="收低频防浑浊，突出清亮高音与扫弦分离度"),
                modulation=ModulationSettings(enabled=False, reason="保持节奏干脆"),
                delay=DelaySettings(enabled=False, reason="节奏段无需明显延迟"),
                reverb=ReverbSettings(enabled=True, type="room", decay=2.2, mix=2.0, reason="短房间混响"),
            ),
            render_cfg={"drive_db": 22.0, "low_cut_hz": 135.0, "mid_boost_db": 2.5, "bass_db": -2.5, "mid_db": 2.0, "treble_db": 4.0, "cab_lp": 5400, "reverb": 0.18},
        ),
        ToneArchetypeDef(
            anchor_id="british_classic_rock_crunch",
            name_zh="英伦经典摇滚 Crunch（Marshall 风格）",
            style_tags=["经典摇滚", "AC/DC", "英伦摇滚"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge", volume=10, tone=8.0),
                compressor=CompressorSettings(enabled=False, reason="电子管箱头自然过载压缩即可"),
                boost=BoostSettings(enabled=False, reason="直接靠箱头中度增益驱动"),
                amp=AmpSettings(voicing="british_crunch", gain=6.0, bass=5.5, mid=6.8, treble=6.5, presence=6.0, eq_reason="中频扎实、颗粒粗犷有力量感"),
                modulation=ModulationSettings(enabled=False, reason="纯箱头质感"),
                delay=DelaySettings(enabled=False, reason="干脆直给的摇滚节奏"),
                reverb=ReverbSettings(enabled=True, type="room", decay=2.0, mix=1.8, reason="贴近录音室自然房声"),
            ),
            render_cfg={"drive_db": 25.0, "bass_db": 1.0, "mid_db": 3.5, "treble_db": 2.0, "cab_lp": 4800, "reverb": 0.18},
        ),
        ToneArchetypeDef(
            anchor_id="ts_boosted_rock_rhythm",
            name_zh="TS 推子 + 紧实摇滚过载节奏",
            style_tags=["流行朋克", "日系摇滚副歌", "硬摇滚"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge", volume=10, tone=8.5),
                compressor=CompressorSettings(enabled=False, reason="前级推子 + 箱头已高度压缩"),
                boost=BoostSettings(enabled=True, type="mid_boost_ts", drive=2.5, tone=6.5, level=8.0, reason="Tube Screamer 风格推子切掉多余低频并顶起 800Hz 中频，让闷音极紧实"),
                amp=AmpSettings(voicing="british_crunch", gain=6.8, bass=4.5, mid=6.5, treble=6.8, presence=6.2, eq_reason="低频利落不散、中高频切割力强"),
                modulation=ModulationSettings(enabled=False, reason="保持节奏清晰度"),
                delay=DelaySettings(enabled=False, reason="副歌扫弦/闷音通常不开延迟"),
                reverb=ReverbSettings(enabled=True, type="room", decay=2.0, mix=1.5, reason="极少混响避免节奏发糊"),
            ),
            render_cfg={"low_cut_hz": 155.0, "mid_boost_db": 5.0, "drive_db": 28.0, "bass_db": -2.0, "mid_db": 3.5, "treble_db": 2.5, "cab_lp": 4900, "reverb": 0.16},
        ),
        ToneArchetypeDef(
            anchor_id="modern_high_gain_tight",
            name_zh="现代紧实高增益（金属 / 核类节奏）",
            style_tags=["现代金属", "Hard Rock", "重型节奏"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge", volume=10, tone=9.0),
                compressor=CompressorSettings(enabled=False, reason="高增益失真自带砖墙压限，建议加噪门而非压缩"),
                boost=BoostSettings(enabled=True, type="mid_boost_ts", drive=1.0, tone=7.0, level=9.0, reason="经典高增益必配：Drive 关小、Level 拉高收紧超低频"),
                amp=AmpSettings(voicing="modern_high_gain", gain=7.8, bass=5.0, mid=5.5, treble=7.2, presence=7.0, eq_reason="低频紧实、中频保留辨识度、高频突出拨片攻击感"),
                modulation=ModulationSettings(enabled=False, reason="重型节奏保持干声"),
                delay=DelaySettings(enabled=False, reason="闷音连击不开延迟"),
                reverb=ReverbSettings(enabled=False, type="room", decay=1.0, mix=0.5, reason="极干近场听感"),
            ),
            render_cfg={"low_cut_hz": 165.0, "mid_boost_db": 4.0, "drive_db": 32.0, "bass_db": -1.5, "mid_db": 1.0, "treble_db": 4.0, "cab_lp": 5100, "reverb": 0.04},
        ),
        ToneArchetypeDef(
            anchor_id="scooped_mid_thrash_metal",
            name_zh="挖中频重金属失真（Scooped Mid）",
            style_tags=["激流金属", "80/90s Metal", "重金属"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge", volume=10, tone=9.5),
                compressor=CompressorSettings(enabled=False, reason="高增益失真已完全压平动态"),
                boost=BoostSettings(enabled=False, reason="直接依靠大箱头重失真与 V 型均衡"),
                amp=AmpSettings(voicing="modern_high_gain", gain=8.5, bass=7.5, mid=2.5, treble=8.0, presence=7.5, eq_reason="典型 V 型均衡：大幅衰减中频、拉高高低频制造凶猛冲击力"),
                modulation=ModulationSettings(enabled=False, reason="无调制"),
                delay=DelaySettings(enabled=False, reason="保持重节奏冲击感"),
                reverb=ReverbSettings(enabled=True, type="room", decay=1.8, mix=1.2, reason="极轻微空间感"),
            ),
            render_cfg={"drive_db": 34.0, "bass_db": 4.5, "mid_db": -6.5, "treble_db": 5.0, "cab_lp": 5200, "reverb": 0.08},
        ),
        ToneArchetypeDef(
            anchor_id="singing_lead_solo_delay",
            name_zh="歌唱感主音 Solo（Boost + 延迟）",
            style_tags=["摇滚 Solo", "流行抒情 Solo", "日摇主音"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge", volume=10, tone=8.0),
                compressor=CompressorSettings(enabled=False, reason="过载与推子已提供绵长延音"),
                boost=BoostSettings(enabled=True, type="mid_boost_ts", drive=3.5, tone=6.0, level=8.0, reason="Solo 段开启中频 Boost 让单音从伴奏里跳出来"),
                amp=AmpSettings(voicing="british_crunch", gain=7.2, bass=4.5, mid=7.5, treble=6.2, presence=5.5, eq_reason="推高 1kHz 中频让单音浑厚顺滑、高频不刺耳"),
                modulation=ModulationSettings(enabled=False, reason="以空间延迟烘托主音为主"),
                delay=DelaySettings(enabled=True, type="analog_tape", time_ms=420.0, subdivision="quarter", mix=3.5, feedback=3.5, reason="模拟延迟填满单音间隙，制造顺滑歌唱感"),
                reverb=ReverbSettings(enabled=True, type="plate", decay=4.0, mix=3.0, reason="板式混响让 Solo 更有立体纵深"),
            ),
            render_cfg={"low_cut_hz": 145.0, "mid_boost_db": 5.5, "drive_db": 27.0, "bass_db": -2.0, "mid_db": 4.5, "treble_db": 1.0, "cab_lp": 4500, "delay_s": 0.42, "delay_mix": 0.28, "reverb": 0.28},
        ),
        ToneArchetypeDef(
            anchor_id="smooth_neck_liquid_solo",
            name_zh="奶油琴颈高增益 Solo（Liquid Lead）",
            style_tags=["抒情摇滚 Solo", "融合爵士", "顺滑主音"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck", volume=10, tone=6.5),
                compressor=CompressorSettings(enabled=False, reason="饱和失真自带极长延音"),
                boost=BoostSettings(enabled=True, type="klon_style", drive=3.0, tone=5.5, level=7.5, reason="增加中频粘稠感与延音顺滑度"),
                amp=AmpSettings(voicing="modern_high_gain", gain=7.5, bass=5.0, mid=7.2, treble=4.5, presence=4.0, eq_reason="收掉高频毛刺，追求厚实圆润的奶油听感"),
                modulation=ModulationSettings(enabled=False, reason="纯延迟+混响润色"),
                delay=DelaySettings(enabled=True, type="analog_tape", time_ms=380.0, subdivision="dotted_8th", mix=3.8, feedback=3.8, reason="暖色延迟增加顺滑延展"),
                reverb=ReverbSettings(enabled=True, type="hall", decay=4.5, mix=3.2, reason="温暖大厅混响"),
            ),
            render_cfg={"low_cut_hz": 130.0, "mid_boost_db": 4.0, "drive_db": 29.0, "bass_db": 0.5, "mid_db": 4.5, "treble_db": -4.5, "cab_lp": 3600, "delay_s": 0.38, "delay_mix": 0.30, "reverb": 0.32},
        ),
        ToneArchetypeDef(
            anchor_id="shoegaze_wall_fuzz",
            name_zh="Fuzz 音墙 / 另类摇滚厚重失真",
            style_tags=["Shoegaze", "Grunge", "另类摇滚"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="neck", volume=10, tone=7.0),
                compressor=CompressorSettings(enabled=False, reason="Fuzz 电路本身已彻底饱和压缩"),
                boost=BoostSettings(enabled=False, reason="Fuzz 放在效果链最前端直推箱头"),
                amp=AmpSettings(voicing="fuzz_stack", gain=8.8, bass=7.0, mid=4.5, treble=6.5, presence=5.5, eq_reason="蓬松宽厚的低频与密集毛刺感谐波"),
                modulation=ModulationSettings(enabled=False, reason="可配合厚重混响营造音墙"),
                delay=DelaySettings(enabled=False, reason="可选在 Fuzz 前/后加混响"),
                reverb=ReverbSettings(enabled=True, type="hall", decay=5.5, mix=4.2, reason="大片混响包裹 Fuzz 形成音墙"),
            ),
            render_cfg={"drive_db": 38.0, "bass_db": 4.0, "mid_db": -2.0, "treble_db": 2.5, "cab_lp": 4400, "reverb": 0.42},
        ),
        ToneArchetypeDef(
            anchor_id="vintage_tremolo_surf",
            name_zh="复古震音 + 弹簧混响清音",
            style_tags=["复古摇滚", "Surf", "独立民谣"],
            recipe=SignalChainRecipe(
                guitar=GuitarSettings(pickup_position="bridge", volume=10, tone=8.5),
                compressor=CompressorSettings(enabled=True, amount=3.0, attack="medium", reason="轻微稳住音量"),
                boost=BoostSettings(enabled=False, reason="复古清音微破"),
                amp=AmpSettings(voicing="american_clean", gain=3.0, bass=5.0, mid=5.0, treble=7.2, presence=6.5, eq_reason="明亮清脆的复古箱头高频"),
                modulation=ModulationSettings(enabled=True, type="tremolo", rate_hz=5.5, depth=6.5, reason="检测到周期性音量颤动（Tremolo）"),
                delay=DelaySettings(enabled=False, reason="弹簧混响为主"),
                reverb=ReverbSettings(enabled=True, type="spring", decay=5.0, mix=4.5, reason="标志性浓郁弹簧混响"),
            ),
            render_cfg={"comp_db": -16, "comp_ratio": 3.0, "drive_db": 4.0, "bass_db": 0.0, "mid_db": -1.5, "treble_db": 4.0, "cab_lp": 5400, "tremolo_hz": 5.5, "reverb": 0.38},
        ),
    ]


def _resolve_default_cab_ir() -> Path | None:
    """Locate a real open-source 4x12 guitar speaker cabinet IR WAV if available."""
    ir_dir = Path(__file__).resolve().parent.parent.parent / "eval" / "assets" / "irs"
    if not ir_dir.exists():
        return None
    for preferred in ("027b-i5-V30-4x12.wav", "C_Mesa_4x12.wav", "027a-i5-V30-4x12.wav"):
        p = ir_dir / preferred
        if p.exists():
            return p
    wavs = sorted(ir_dir.glob("*.wav"))
    return wavs[0] if wavs else None


def render_archetype_audio(di_stereo: np.ndarray, sr: int, cfg: Dict[str, Any]) -> np.ndarray:
    """Render a clean DI clip through a Pedalboard virtual amp/pedal chain (with real Cab IR when available)."""
    from pedalboard import (
        Chorus,
        Compressor,
        Convolution,
        Delay,
        Distortion,
        HighShelfFilter,
        HighpassFilter,
        LowShelfFilter,
        LowpassFilter,
        PeakFilter,
        Pedalboard,
        Reverb,
    )

    chain = []
    if "comp_db" in cfg:
        chain.append(
            Compressor(
                threshold_db=float(cfg["comp_db"]),
                ratio=float(cfg.get("comp_ratio", 4.0)),
                attack_ms=6.0 if float(cfg.get("comp_ratio", 4.0)) >= 6.0 else 18.0,
                release_ms=120.0,
            )
        )
    if "low_cut_hz" in cfg:
        chain.append(HighpassFilter(cutoff_frequency_hz=float(cfg["low_cut_hz"])))
    if "mid_boost_db" in cfg:
        chain.append(PeakFilter(cutoff_frequency_hz=950.0, gain_db=float(cfg["mid_boost_db"]), q=1.1))
    if float(cfg.get("drive_db", 0.0)) > 0.1:
        chain.append(Distortion(drive_db=float(cfg["drive_db"])))

    # 3-Band Amp Tone Stack + Real 4x12 Guitar Speaker Cabinet IR Convolution!
    if abs(float(cfg.get("bass_db", 0.0))) > 0.1:
        chain.append(LowShelfFilter(cutoff_frequency_hz=220.0, gain_db=float(cfg["bass_db"])))
    if abs(float(cfg.get("mid_db", 0.0))) > 0.1:
        chain.append(PeakFilter(cutoff_frequency_hz=850.0, gain_db=float(cfg["mid_db"]), q=0.9))
    if abs(float(cfg.get("treble_db", 0.0))) > 0.1:
        chain.append(HighShelfFilter(cutoff_frequency_hz=2400.0, gain_db=float(cfg["treble_db"])))

    cab_ir = _resolve_default_cab_ir()
    cab_lp = float(cfg.get("cab_lp", 4800.0))
    if cab_ir is not None:
        chain.append(Convolution(str(cab_ir), mix=1.0))
        if cab_lp < 4500.0:
            chain.append(LowpassFilter(cutoff_frequency_hz=cab_lp))
    else:
        chain.append(PeakFilter(cutoff_frequency_hz=155.0, gain_db=2.5, q=0.9))
        chain.append(LowpassFilter(cutoff_frequency_hz=cab_lp))
        chain.append(LowpassFilter(cutoff_frequency_hz=min(cab_lp + 600.0, 5800.0)))

    if "chorus" in cfg:
        chain.append(Chorus(rate_hz=1.2, depth=float(cfg["chorus"]), mix=0.5))
    if "delay_s" in cfg:
        chain.append(Delay(delay_seconds=float(cfg["delay_s"]), feedback=0.42, mix=float(cfg.get("delay_mix", 0.3))))
    if float(cfg.get("reverb", 0.0)) > 0.01:
        wet = float(cfg["reverb"])
        chain.append(Reverb(room_size=min(0.92, 0.25 + wet * 1.2), wet_level=wet, dry_level=1.0 - wet * 0.35))

    board = Pedalboard(chain)
    rendered = board(di_stereo.astype(np.float32), sr)

    # Optional Tremolo AM modulation
    if "tremolo_hz" in cfg:
        t = np.arange(rendered.shape[1], dtype=np.float32) / sr
        lfo = 0.65 + 0.35 * np.sin(2.0 * np.pi * float(cfg["tremolo_hz"]) * t)
        rendered = rendered * lfo[None, :]

    # RMS-normalize every rendered archetype to -16 dBFS so clean/crunch/high-gain
    # all sit at realistic guitar mix volume when passing through Demucs calibration!
    rms = float(np.sqrt(np.mean(rendered**2))) + 1e-8
    target_rms = 10.0 ** (-16.0 / 20.0)
    rendered = rendered * (target_rms / rms)
    peak = float(np.max(np.abs(rendered))) + 1e-8
    if peak > 0.92:
        rendered = rendered * (0.92 / peak)
    return rendered.astype(np.float32)


def _dsp_to_vector(f: DSPFeatures, high_register: bool = False) -> np.ndarray:
    """Convert DSPFeatures to a weighted comparison vector for Anchor Tone retrieval."""
    # When guitar plays high-register solo notes (>260Hz), low 80-250Hz energy is naturally absent;
    # downweight low-band distance so solo tones match lead archetypes accurately!
    low_w = 0.04 if high_register else 0.30
    tight_w = 0.04 if high_register else 0.25
    return np.array(
        [
            f.gain_score * 1.9,
            (25.0 - f.spectral_contrast_midhigh) * 0.45,
            np.log10(max(f.spectral_flatness_midhigh, 1e-5)) * 0.9,
            f.crest_factor_db * 0.45,
            f.ltas_bands_db["low_80_250"] * low_w,
            f.ltas_bands_db["low_mid_250_700"] * 0.20,
            f.ltas_bands_db["high_mid_700_2000"] * 0.32,
            f.ltas_bands_db["high_2000_5000"] * 0.35,
            f.mid_hump_ratio_db * 0.45,
            f.low_tightness_db * tight_w,
            min(f.rt60_proxy_sec, 3.5) * 0.35,
            (3.2 if f.delay_detected else 0.0),
            (3.0 if f.tremolo_hz is not None else 0.0),
            f.chorus_score * 2.0,
        ],
        dtype=np.float64,
    )


def _synth_calibration_backing(sr: int, duration_sec: float, bpm: float = 120.0) -> np.ndarray:
    """Light rock drums + bass bed used to calibrate archetype fingerprints through Demucs."""
    rng = np.random.default_rng(123)
    n = int(sr * duration_sec)
    bed = np.zeros(n, dtype=np.float32)
    beat = 60.0 / bpm
    t = 0.0
    step = 0
    while t < duration_sec - 0.1:
        s = int(t * sr)
        if step % 4 == 0:
            dur = int(0.15 * sr)
            tt = np.arange(dur, dtype=np.float32) / sr
            freq = 115.0 * np.exp(-tt * 22.0) + 48.0
            kick = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-tt * 14.0) * 0.38
            e = min(n, s + dur)
            bed[s:e] += kick[: e - s]
        if step % 4 == 2:
            dur = int(0.12 * sr)
            tt = np.arange(dur, dtype=np.float32) / sr
            snare = rng.uniform(-1.0, 1.0, dur).astype(np.float32) * np.exp(-tt * 24.0) * 0.22
            e = min(n, s + dur)
            bed[s:e] += snare[: e - s]
        if step % 2 == 0:
            dur_b = int(beat * 0.85 * sr)
            tt_b = np.arange(dur_b, dtype=np.float32) / sr
            bass = np.sin(2.0 * np.pi * 41.2 * tt_b) * np.exp(-tt_b * 3.0) * 0.24
            e = min(n, s + dur_b)
            bed[s:e] += bass[: e - s]
        t += beat * 0.5
        step += 1
    return np.stack([bed, bed], axis=0)


class SyntheticToneBank:
    """Manages programmatic generation, Demucs/BS-RoFormer domain calibration, caching, retrieval, and DSP-delta refinement."""

    def __init__(
        self,
        cache_path: Path,
        demucs_calibrate: bool = True,
        device: str | None = None,
        calibration_mode: str | None = None,
    ):
        self.cache_path = cache_path
        self.demucs_calibrate = demucs_calibrate
        self.device = device
        if calibration_mode is not None:
            self.calibration_mode = calibration_mode
        else:
            self.calibration_mode = "htdemucs_6s" if demucs_calibrate else "none"
        self.archetypes = get_builtin_archetypes()
        self.anchor_map: Dict[str, ToneArchetypeDef] = {a.anchor_id: a for a in self.archetypes}
        self.fingerprints: Dict[str, DSPFeatures] = {}
        self._load_or_build()

    def _run_batch_roformer_calibration(
        self, rendered_clips: List[np.ndarray], sr: int
    ) -> List[np.ndarray]:
        """Mix all archetypes with a drum/bass bed, run ONE fast GPU BS-RoFormer-SW pass, and slice back."""
        import shutil
        import tempfile
        import soundfile as sf
        from app.audio.separator import GUITAR_ROFORMER_CKPT, _read_stereo_float, _run_roformer_stage_all

        clip_len = rendered_clips[0].shape[1]
        bed = _synth_calibration_backing(sr, clip_len / sr, bpm=120.0)[:, :clip_len]

        mixed_clips = []
        for clip in rendered_clips:
            m = clip * 0.78 + bed * 0.45
            peak = float(np.max(np.abs(m))) + 1e-8
            if peak > 0.95:
                m = m * (0.95 / peak)
            mixed_clips.append(m.astype(np.float32))

        full_batch = np.concatenate(mixed_clips, axis=1)  # (2, N * clip_len)
        tmp_dir = Path(tempfile.mkdtemp(prefix="tonecraft_roformer_cal_"))
        try:
            mix_wav = tmp_dir / "calibration_batch.wav"
            sf.write(str(mix_wav), full_batch.T, sr, subtype="PCM_16")
            stem_map = _run_roformer_stage_all(
                input_wav=mix_wav,
                tmp_out_dir=tmp_dir / "out",
                model_filename=GUITAR_ROFORMER_CKPT,
                mdxc_overlap=2,
            )
            gtr_wav = stem_map.get("guitar")
            if gtr_wav is None:
                raise RuntimeError("BS-RoFormer-SW 校准未返回 guitar 音轨")
            sep_full, sep_sr = _read_stereo_float(gtr_wav)
            if sep_sr != sr:
                import librosa

                sep_full = np.stack(
                    [librosa.resample(sep_full[c], orig_sr=sep_sr, target_sr=sr) for c in range(2)],
                    axis=0,
                ).astype(np.float32)

            calibrated = []
            for i in range(len(rendered_clips)):
                s = i * clip_len
                e = min(sep_full.shape[1], s + clip_len)
                chunk = sep_full[:, s:e]
                if chunk.shape[1] < clip_len:
                    chunk = np.pad(chunk, ((0, 0), (0, clip_len - chunk.shape[1])), mode="constant")
                calibrated.append(chunk.astype(np.float32))
            return calibrated
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _run_batch_demucs_calibration(
        self, rendered_clips: List[np.ndarray], sr: int
    ) -> List[np.ndarray]:
        """Mix all archetypes with a drum/bass bed, run ONE fast GPU Demucs pass, and slice back."""
        import os
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        clip_len = rendered_clips[0].shape[1]
        bed = _synth_calibration_backing(sr, clip_len / sr, bpm=120.0)[:, :clip_len]

        mixed_clips = []
        for clip in rendered_clips:
            m = clip * 0.78 + bed * 0.45
            peak = float(np.max(np.abs(m))) + 1e-8
            if peak > 0.95:
                m = m * (0.95 / peak)
            mixed_clips.append(m.astype(np.float32))

        full_batch = np.concatenate(mixed_clips, axis=1)  # (2, N * clip_len)
        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")

        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            model = get_model("htdemucs_6s")
        except Exception:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            model = get_model("htdemucs_6s")

        model.to(resolved_device)
        model.eval()

        wav_t = torch.from_numpy(full_batch).unsqueeze(0).to(resolved_device)
        ref = wav_t.mean(dim=1)
        ref_mean = ref.mean()
        ref_std = ref.std().clamp_min(1e-8)
        with torch.no_grad():
            sources = apply_model(
                model,
                (wav_t - ref_mean) / ref_std,
                device=resolved_device,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
            )
        sources = (sources * ref_std + ref_mean).squeeze(0).cpu().numpy()
        guitar_idx = list(model.sources).index("guitar")
        sep_full = sources[guitar_idx]  # (2, total_samples)

        calibrated = []
        for i in range(len(rendered_clips)):
            s = i * clip_len
            e = s + clip_len
            calibrated.append(sep_full[:, s:e].astype(np.float32))
        return calibrated

    def _load_or_build(self) -> None:
        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if len(raw) == len(self.archetypes):
                    self.fingerprints = {k: DSPFeatures(**v) for k, v in raw.items()}
                    return
            except Exception:
                pass

        sr = 44100
        di = synthesize_clean_di_guitar(sr=sr, duration_sec=6.0)
        dry_list = [render_archetype_audio(di, sr, arch.render_cfg) for arch in self.archetypes]

        if self.calibration_mode == "bs_roformer_sw":
            cal_list = self._run_batch_roformer_calibration(dry_list, sr)
        elif self.calibration_mode == "htdemucs_6s":
            cal_list = self._run_batch_demucs_calibration(dry_list, sr)
        else:
            cal_list = dry_list

        for arch, dry_clip, cal_clip in zip(self.archetypes, dry_list, cal_list):
            feats = extract_segment_dsp_features(cal_clip, sr, bpm=120.0)
            # Strict guard against separation anchor attenuation/collapse (e.g. -39dB dark bleed!)
            if self.calibration_mode != "none" and (feats.active_ratio < 0.55 or feats.rms_db < -28.0):
                feats = extract_segment_dsp_features(dry_clip, sr, bpm=120.0)
            self.fingerprints[arch.anchor_id] = feats

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v.model_dump() for k, v in self.fingerprints.items()}
        self.cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def match_and_refine(
        self, seg_dsp: DSPFeatures
    ) -> Tuple[ToneArchetypeDef, float, SignalChainRecipe]:
        """Two-Stage Hierarchical Multi-Branch Tone Matching (ToneRouter v2) + Physical DSP Delta Fine-Tuning."""
        from app.tone_db.style_learner import get_learned_style_model
        from app.tone_db.tone_router import route_tone_branch, score_candidate_in_branch

        high_register = seg_dsp.median_f0_hz >= 260.0
        branch = route_tone_branch(seg_dsp)
        arch_by_id = {a.anchor_id: a for a in self.archetypes}
        candidates = [arch_by_id[cid] for cid in branch.candidate_ids if cid in arch_by_id]
        if not candidates:
            candidates = list(self.archetypes)

        learned_model = get_learned_style_model()
        style_probs = learned_model.predict_style_probs(seg_dsp) if learned_model.is_ready else {}
        best_arch = candidates[0]
        best_dist = 1e9

        for arch in candidates:
            ref_dsp = self.fingerprints[arch.anchor_id]
            dist = score_candidate_in_branch(branch, arch.anchor_id, seg_dsp, ref_dsp)
            # Calibrated learned prior breaks close ties within the physically valid branch
            if style_probs:
                dist -= learned_model.anchor_prior_bonus(arch.anchor_id, style_probs)
            if dist < best_dist:
                best_dist = dist
                best_arch = arch

        match_score = round(float(np.exp(-max(best_dist, 0.0) / 8.0)), 3)
        ref_dsp = self.fingerprints[best_arch.anchor_id]
        recipe = best_arch.recipe.model_copy(deep=True)

        # --- DSP Delta Fine-Tuning ---
        # 1. Pitch-register compensated 3-Band EQ delta (damped & clamped to prevent cab-mismatch overshoot)
        register_high_bias = np.clip((seg_dsp.median_f0_hz - 240.0) / 180.0, -1.0, 2.5) * 1.2
        d_low = (
            0.0
            if high_register
            else (seg_dsp.ltas_bands_db["low_80_250"] - ref_dsp.ltas_bands_db["low_80_250"])
        )
        d_mid = seg_dsp.ltas_bands_db["high_mid_700_2000"] - ref_dsp.ltas_bands_db["high_mid_700_2000"]
        d_high = (
            seg_dsp.ltas_bands_db["high_2000_5000"]
            - ref_dsp.ltas_bands_db["high_2000_5000"]
            - register_high_bias
        )

        recipe.amp.bass = round(float(np.clip(recipe.amp.bass + np.clip(d_low * 0.14, -1.5, 1.5), 2.5, 8.5)), 1)
        recipe.amp.mid = round(float(np.clip(recipe.amp.mid + np.clip(d_mid * 0.15, -1.6, 1.6), 2.0, 8.5)), 1)
        recipe.amp.treble = round(float(np.clip(recipe.amp.treble + np.clip(d_high * 0.14, -1.5, 1.5), 2.5, 8.5)), 1)

        eq_notes = []
        if d_low > 2.2:
            eq_notes.append(f"低频比基准更厚 (+{d_low:.1f} dB)")
        elif d_low < -2.2:
            eq_notes.append(f"低频更收紧 ({d_low:.1f} dB)")
        if d_mid > 2.0:
            eq_notes.append(f"中频更突出 (+{d_mid:.1f} dB)")
        elif d_mid < -2.0:
            eq_notes.append(f"中频略挖空 ({d_mid:.1f} dB)")
        if d_high > 2.2:
            eq_notes.append(f"高频更亮 (+{d_high:.1f} dB)")
        elif d_high < -2.2:
            eq_notes.append(f"高频更柔和 ({d_high:.1f} dB)")
        if eq_notes:
            recipe.amp.eq_reason = f"{recipe.amp.eq_reason}；实测频谱微调：{'、'.join(eq_notes)}。"

        # 2. Gain delta adjustment
        d_gain = seg_dsp.gain_score - ref_dsp.gain_score
        recipe.amp.gain = round(float(np.clip(recipe.amp.gain + d_gain * 0.45, 1.0, 9.5)), 1)

        # 3. Within-song Boost detection override
        if (
            seg_dsp.gain_score >= 4.8
            and (
                (seg_dsp.within_song_mid_jump_db >= 1.3 and seg_dsp.within_song_gain_jump >= 0.9)
                or (seg_dsp.mid_hump_ratio_db >= 0.9 and seg_dsp.low_tightness_db <= -1.0)
            )
        ):
            recipe.boost.enabled = True
            recipe.boost.type = recipe.boost.type or "mid_boost_ts"
            recipe.boost.drive = round(max(recipe.boost.drive, 2.0), 1)
            recipe.boost.level = round(max(recipe.boost.level, 7.5), 1)
            recipe.boost.tone = round(max(recipe.boost.tone, 6.0), 1)
            recipe.boost.reason = (
                f"检测到中频凸起 ({seg_dsp.mid_hump_ratio_db:+.1f} dB) 且低频收紧"
                + (
                    f"，相对歌内低增益段中频跃升 {seg_dsp.within_song_mid_jump_db:+.1f} dB"
                    if seg_dsp.within_song_mid_jump_db >= 1.5
                    else ""
                )
                + "，建议前级开启 TS/中频 Boost 推箱头。"
            )

        # 4. Compressor refinement (decoupled from heavy distortion)
        if seg_dsp.gain_score >= 5.5:
            recipe.compressor.enabled = False
            recipe.compressor.amount = 0.0
            recipe.compressor.reason = (
                f"当前失真度较高 (Gain分 {seg_dsp.gain_score:.1f}/10)，削波本身已压平动态，无需额外开压缩以免放大底噪。"
            )
        else:
            if seg_dsp.crest_factor_db <= 11.2 or seg_dsp.onset_peak_iqr_db <= 2.5:
                comp_amt = float(np.clip((15.0 - seg_dsp.crest_factor_db) * 1.15, 3.5, 8.5))
                atk = "fast" if seg_dsp.onset_attack_slope < 0.55 else "slow"
                recipe.compressor.enabled = True
                recipe.compressor.amount = round(comp_amt, 1)
                recipe.compressor.attack = atk
                recipe.compressor.reason = (
                    f"清音/轻过载段波峰因数较低 ({seg_dsp.crest_factor_db:.1f} dB)，动态紧凑，建议开启"
                    f"{'快启动' if atk == 'fast' else '慢启动'}压缩稳住拨弦力度。"
                )
            elif seg_dsp.crest_factor_db >= 15.0:
                recipe.compressor.enabled = False
                recipe.compressor.amount = 0.0
                recipe.compressor.reason = (
                    f"拨弦动态起伏明显 (波峰因数 {seg_dsp.crest_factor_db:.1f} dB)，建议关闭压缩保留手部触弦表现力。"
                )

        # 5. Delay refinement
        if seg_dsp.delay_detected and seg_dsp.delay_ms is not None:
            recipe.delay.enabled = True
            recipe.delay.time_ms = seg_dsp.delay_ms
            recipe.delay.subdivision = seg_dsp.delay_subdivision or "custom"
            recipe.delay.type = recipe.delay.type or ("digital" if seg_dsp.gain_score < 4.5 else "analog_tape")
            recipe.delay.mix = round(max(recipe.delay.mix, 3.2), 1)
            recipe.delay.feedback = round(max(recipe.delay.feedback, 3.5), 1)
            recipe.delay.reason = (
                f"包络自相关检测到明显节拍回声（约 {seg_dsp.delay_ms:.0f} ms / {recipe.delay.subdivision}，置信度 {seg_dsp.delay_confidence:.2f}）。"
            )

        # 6. Reverb refinement
        if seg_dsp.rt60_proxy_sec >= 1.6:
            recipe.reverb.enabled = True
            recipe.reverb.decay = round(float(np.clip(seg_dsp.rt60_proxy_sec * 2.2, 3.5, 8.5)), 1)
            recipe.reverb.mix = round(float(np.clip(2.0 + seg_dsp.rt60_proxy_sec * 1.2, 2.8, 6.5)), 1)
            recipe.reverb.reason = f"乐句尾音衰减较长 (RT60 估计 {seg_dsp.rt60_proxy_sec:.2f} s)，空间感较浓。"
        elif seg_dsp.rt60_proxy_sec <= 0.45 and seg_dsp.gain_score >= 5.5:
            recipe.reverb.enabled = False
            recipe.reverb.mix = 0.5
            recipe.reverb.reason = f"尾音收得极干 (RT60 {seg_dsp.rt60_proxy_sec:.2f} s)，建议关闭或仅留极少房间混响。"

        # 7. Modulation refinement
        if seg_dsp.tremolo_hz is not None:
            recipe.modulation.enabled = True
            recipe.modulation.type = "tremolo"
            recipe.modulation.rate_hz = seg_dsp.tremolo_hz
            recipe.modulation.depth = 6.5
            recipe.modulation.reason = f"振幅包络检测到 {seg_dsp.tremolo_hz:.1f} Hz 周期震音（Tremolo）。"
        elif seg_dsp.chorus_score >= 0.45 and seg_dsp.gain_score < 4.5 and not recipe.delay.enabled:
            recipe.modulation.enabled = True
            recipe.modulation.type = "chorus"
            recipe.modulation.rate_hz = 1.2
            recipe.modulation.depth = round(float(np.clip(seg_dsp.chorus_score * 8.0, 3.5, 7.5)), 1)
            recipe.modulation.reason = f"中高频立体声相干度偏低 (宽度 {seg_dsp.chorus_score:.2f})，带有明显合唱/立体声空间调制感。"

        return best_arch, match_score, recipe
