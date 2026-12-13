import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BookmarkPlus, Info, Play, Repeat, RotateCcw, Square, Trash2 } from "lucide-react";
import {
  deleteUserPresetApi,
  fetchTonePreviewBlob,
  fetchUserPresets,
  saveUserPresetApi,
} from "../api";
import type {
  PreviewAmpVoicing,
  PreviewPickupPosition,
  PreviewRiffStyle,
  SignalChainRecipe,
  TonePreviewPayload,
  UserTonePreset,
} from "../types";
import { RotaryKnob } from "./RotaryKnob";

interface PedalboardRackProps {
  recipe: SignalChainRecipe;
  segmentKey: string;
  songTitle?: string;
  resultId?: string;
  segmentStartSec?: number;
  segmentEndSec?: number;
}

type ChainNodeId = "guitar" | "comp" | "boost" | "amp" | "chorus" | "delay" | "reverb";

const PICKUP_OPTIONS: Array<{
  id: PreviewPickupPosition;
  short: string;
  label: string;
  toneDesc: string;
}> = [
  {
    id: "neck",
    short: "琴颈",
    label: "琴颈档 (Neck)",
    toneDesc: "音色最温暖浑厚、低中频饱满、高频柔和，适合爵士/布鲁斯/抒情分解与圆润 Solo。",
  },
  {
    id: "neck_middle",
    short: "颈+中",
    label: "琴颈+中 (Pos 4)",
    toneDesc: "双线圈并联相位抵消产生经典「玻璃感」泛音，清亮通透，非常适合流行与日摇清音。",
  },
  {
    id: "middle",
    short: "颈+桥",
    label: "琴颈+琴桥 / 中间档 (Both)",
    toneDesc: "兼顾琴颈厚度与琴桥清晰度，中频微凹、带空心光泽，适合和弦扫弦与清脆节奏。",
  },
  {
    id: "bridge_middle",
    short: "桥+中",
    label: "琴桥+中 (Pos 2)",
    toneDesc: "清脆紧实、带强烈颗粒弹跳感（Quack），是 Funk 16 分切音与 City Pop 律动首选。",
  },
  {
    id: "bridge",
    short: "琴桥",
    label: "琴桥档 (Bridge)",
    toneDesc: "输出最高、低频收紧、中高频冲击力与咬合力最强，推失真不易糊，适合摇滚/金属/穿透力主音。",
  },
];

const RIFF_CLIPS: Array<{
  id: PreviewRiffStyle;
  label: string;
  desc: string;
}> = [
  { id: "arpeggio_and_chords", label: "清音分解", desc: "真人 Telecaster 实录分解和弦（听琴颈/琴桥、合唱与混响）" },
  { id: "clean_funk", label: "Funk 律动", desc: "真人实录切分律动 Riff（听压缩、高频与琴桥+中档颗粒感）" },
  { id: "blues_crunch", label: "布鲁斯推弦", desc: "真人实录布鲁斯推弦与九和弦（听轻过载、TS Boost 与动态）" },
  { id: "rock_riff", label: "另类摇滚", desc: "真人实录强力和弦扫弦（听 Gain 失真度与 Bass/Mid/Treble）" },
  { id: "metal_chug", label: "高速闷音", desc: "真人实录紧实 Palm-Mute 切分（听高增益紧实度与中频挖空）" },
  { id: "lead_solo", label: "抒情 Solo", desc: "真人实录高把位推弦独奏（听延音、Delay 延迟回声与空间感）" },
  { id: "song_guitar", label: "当前段落原轨", desc: "直接使用当前歌曲分轨吉他段过箱头/EQ/混响（适合对比精调）" },
];

const BOOST_TYPES: Array<{
  id: TonePreviewPayload["boost_type"];
  label: string;
  effectDesc: string;
}> = [
  {
    id: "mid_boost_ts",
    label: "TS 中频推",
    effectDesc: "经典 Tube Screamer 风格：切掉 175Hz 以下低频淤泥、凸起 760Hz 中频，让失真更紧实、Solo 穿出乐队。",
  },
  {
    id: "klon_style",
    label: "Klon 透明推",
    effectDesc: "保留原琴清音动态与泛音颗粒，微微抬升 1.1kHz 中高频光泽，适合日摇/布鲁斯加厚音头。",
  },
  {
    id: "clean_boost",
    label: "Clean 净推",
    effectDesc: "几乎不改变频响、纯净抬高输入电平，用来把清音箱头推到微破音（Edge of Breakup）或给 Solo 提音量。",
  },
  {
    id: "treble_boost",
    label: "Treble 高频推",
    effectDesc: "经典英伦高频激励：大幅收紧低频并增强 2.2kHz 以上咬合感，让暗沉箱头瞬间变得锋利清脆。",
  },
];

const VOICING_OPTIONS: Array<{
  id: PreviewAmpVoicing;
  label: string;
  short: string;
  effectDesc: string;
}> = [
  {
    id: "american_clean",
    label: "美式清音 (Fender)",
    short: "Fender 清音",
    effectDesc: "经典美式电子管清音：高动态余量、略收中频、高频清亮如玻璃，最适合流行/Funk/分解清音。",
  },
  {
    id: "british_chime",
    label: "英伦清脆 (Vox)",
    short: "Vox 清脆",
    effectDesc: "A 类电子管铃铛感（Chime）：中高频清脆带颗粒感，轻拨干净、重拨自然破音，适合英伦摇滚与日摇。",
  },
  {
    id: "british_crunch",
    label: "英伦过载 (Marshall)",
    short: "Marshall 过载",
    effectDesc: "经典摇滚中频咆哮：1.1kHz 饱满有力、颗粒粗糙带冲劲，是硬摇滚/朋克/日摇副歌扫弦标杆。",
  },
  {
    id: "modern_high_gain",
    label: "现代高增益 (Mesa/5150)",
    short: "Mesa 高增益",
    effectDesc: "多级级联高增益：极强延音与紧实低音闷音响应，中频微凹、高频锋利，适合金属与现代重型主音。",
  },
  {
    id: "fuzz_stack",
    label: "Fuzz 音墙",
    short: "Fuzz 音墙",
    effectDesc: "极端方波削波与厚重低频毛刺：制造迷幻/盯鞋/车库摇滚般的厚重音墙包裹感。",
  },
  {
    id: "jazz_solid_state",
    label: "爵士晶体管 (JC-120)",
    short: "JC-120 爵士",
    effectDesc: "极致干净不破音的晶体管箱头：频响平直温润，配合内置立体声合唱是爵士与 80s City Pop 经典。",
  },
];

function normalizeVoicing(raw: string): PreviewAmpVoicing {
  const valid: PreviewAmpVoicing[] = [
    "american_clean",
    "british_chime",
    "british_crunch",
    "modern_high_gain",
    "fuzz_stack",
    "jazz_solid_state",
  ];
  return (valid.includes(raw as PreviewAmpVoicing) ? raw : "american_clean") as PreviewAmpVoicing;
}

function defaultClipForRecipe(r: SignalChainRecipe): PreviewRiffStyle {
  if (r.amp.gain >= 7.8) return "metal_chug";
  if (r.amp.gain >= 5.5) return "rock_riff";
  if (r.amp.gain >= 3.6) return "blues_crunch";
  if (r.compressor.enabled && r.compressor.amount >= 6.0) return "clean_funk";
  return "arpeggio_and_chords";
}

function recipeToPreview(r: SignalChainRecipe): TonePreviewPayload {
  return {
    riff_style: defaultClipForRecipe(r),
    pickup_position: r.guitar.pickup_position || "bridge",
    guitar_volume: r.guitar.volume ?? 10.0,
    guitar_tone: r.guitar.tone ?? 8.5,
    comp_enabled: r.compressor.enabled,
    comp_amount: r.compressor.amount,
    boost_enabled: r.boost.enabled,
    boost_type: r.boost.type || "mid_boost_ts",
    boost_drive: r.boost.drive || 2.5,
    boost_level: r.boost.level || 7.5,
    amp_voicing: normalizeVoicing(r.amp.voicing),
    amp_gain: r.amp.gain,
    bass: r.amp.bass,
    mid: r.amp.mid,
    treble: r.amp.treble,
    chorus_enabled: r.modulation.enabled && r.modulation.type === "chorus",
    delay_enabled: r.delay.enabled,
    delay_ms: r.delay.time_ms || 375,
    delay_mix: r.delay.mix || 3.2,
    reverb_enabled: r.reverb.enabled,
    reverb_mix: r.reverb.mix || 2.5,
  };
}

function describeGainLevel(gain: number): string {
  if (gain <= 2.5) return "纯净清音（零破音，保留完整拨弦动态）";
  if (gain <= 4.5) return "微破音 / 轻过载（重拨出颗粒，轻拨回清音）";
  if (gain <= 7.0) return "饱满摇滚过载 Crunch（和弦有力、层次分明）";
  return "高增益饱和失真（强压缩延音，适合重型节奏/歌唱感 Solo）";
}

function describeEqBalance(bass: number, mid: number, treble: number): string {
  const notes: string[] = [];
  if (bass <= 3.5) notes.push("低频收紧不浑浊");
  else if (bass >= 7.0) notes.push("低频厚重下潜深");
  if (mid <= 3.5) notes.push("中频挖空 (Scoop) 显现代重型");
  else if (mid >= 6.8) notes.push("中频凸起、人声/乐队穿透力极强");
  if (treble <= 3.5) notes.push("高频温润暗暖");
  else if (treble >= 7.0) notes.push("高频清亮、拨弦咬合锋利");
  return notes.length ? notes.join(" · ") : "三频均衡自然，作为中性基准音色";
}

export const PedalboardRack: React.FC<PedalboardRackProps> = ({
  recipe,
  segmentKey,
  songTitle,
  resultId,
  segmentStartSec,
  segmentEndSec,
}) => {
  const [params, setParams] = useState<TonePreviewPayload>(() => recipeToPreview(recipe));
  const [selectedNode, setSelectedNode] = useState<ChainNodeId>("amp");
  const [loopEnabled, setLoopEnabled] = useState(true);
  const [rendering, setRendering] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [previewErr, setPreviewErr] = useState<string | null>(null);

  // User Saved Tone Presets
  const [presets, setPresets] = useState<UserTonePreset[]>([]);
  const [presetNameInput, setPresetNameInput] = useState("");
  const [savingPreset, setSavingPreset] = useState(false);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  useEffect(() => {
    fetchUserPresets()
      .then((res) => setPresets(res.presets || []))
      .catch(() => {});
  }, []);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const playingRef = useRef(false);
  const loopRef = useRef(true);
  const reqIdRef = useRef(0);
  const debounceRef = useRef<number | null>(null);
  const lastRenderedClipRef = useRef<PreviewRiffStyle>(params.riff_style);

  useEffect(() => {
    loopRef.current = loopEnabled;
    if (audioRef.current) {
      audioRef.current.loop = loopEnabled;
    }
  }, [loopEnabled]);

  const stopPreview = useCallback(() => {
    reqIdRef.current += 1;
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    if (audioRef.current) {
      audioRef.current.onended = null;
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      audioRef.current = null;
    }
    if (blobUrlRef.current) {
      URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = null;
    }
    playingRef.current = false;
    setPlaying(false);
    setRendering(false);
  }, []);

  useEffect(() => {
    setParams(recipeToPreview(recipe));
    stopPreview();
  }, [segmentKey, recipe, stopPreview]);

  useEffect(() => {
    return () => {
      stopPreview();
    };
  }, [stopPreview]);

  const renderAndPlay = useCallback(
    async (targetParams: TonePreviewPayload, keepPosition: boolean) => {
      const myReqId = ++reqIdRef.current;
      setRendering(true);
      setPreviewErr(null);
      try {
        const reqPayload: TonePreviewPayload =
          targetParams.riff_style === "song_guitar" && resultId
            ? {
                ...targetParams,
                result_id: resultId,
                segment_start_sec: segmentStartSec ?? 0,
                segment_end_sec: segmentEndSec ?? 8.5,
              }
            : targetParams;
        const blob = await fetchTonePreviewBlob(reqPayload);
        if (myReqId !== reqIdRef.current) {
          return;
        }
        const prevAudio = audioRef.current;
        const prevTime =
          keepPosition && prevAudio && lastRenderedClipRef.current === targetParams.riff_style
            ? prevAudio.currentTime
            : 0;

        const url = URL.createObjectURL(blob);
        const nextAudio = new Audio(url);
        nextAudio.loop = loopRef.current;
        nextAudio.onended = () => {
          if (!loopRef.current && audioRef.current === nextAudio) {
            playingRef.current = false;
            setPlaying(false);
          }
        };

        if (prevTime > 0.05) {
          await new Promise<void>((resolve) => {
            const onReady = () => {
              nextAudio.removeEventListener("loadedmetadata", onReady);
              if (Number.isFinite(nextAudio.duration) && nextAudio.duration > 0.2) {
                nextAudio.currentTime = prevTime % nextAudio.duration;
              }
              resolve();
            };
            nextAudio.addEventListener("loadedmetadata", onReady);
            if (nextAudio.readyState >= 1) onReady();
          });
        }

        if (myReqId !== reqIdRef.current) {
          URL.revokeObjectURL(url);
          return;
        }

        await nextAudio.play();

        if (prevAudio) {
          prevAudio.onended = null;
          prevAudio.pause();
        }
        if (blobUrlRef.current) {
          URL.revokeObjectURL(blobUrlRef.current);
        }

        audioRef.current = nextAudio;
        blobUrlRef.current = url;
        lastRenderedClipRef.current = targetParams.riff_style;
        playingRef.current = true;
        setPlaying(true);
      } catch (err) {
        if (myReqId === reqIdRef.current) {
          setPreviewErr(err instanceof Error ? err.message : "试听渲染失败");
        }
      } finally {
        if (myReqId === reqIdRef.current) {
          setRendering(false);
        }
      }
    },
    [resultId, segmentStartSec, segmentEndSec]
  );

  const scheduleLiveUpdate = useCallback(
    (nextParams: TonePreviewPayload, keepPosition: boolean) => {
      if (!playingRef.current) return;
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
      }
      debounceRef.current = window.setTimeout(() => {
        debounceRef.current = null;
        if (playingRef.current) {
          void renderAndPlay(nextParams, keepPosition);
        }
      }, 140);
    },
    [renderAndPlay]
  );

  const patch = (partial: Partial<TonePreviewPayload>, resetPos = false) => {
    setParams((prev) => {
      const next = { ...prev, ...partial };
      scheduleLiveUpdate(next, !resetPos);
      return next;
    });
  };

  const handleTogglePlay = async () => {
    if (playing) {
      stopPreview();
      return;
    }
    await renderAndPlay(params, false);
  };

  const handleReset = () => {
    const fresh = recipeToPreview(recipe);
    setActivePresetId(null);
    setParams(fresh);
    scheduleLiveUpdate(fresh, false);
  };

  const handleSavePreset = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = presetNameInput.trim();
    if (!trimmed) return;
    setSavingPreset(true);
    setPreviewErr(null);
    try {
      const res = await saveUserPresetApi(trimmed, params, songTitle);
      setPresets(res.presets);
      setActivePresetId(res.preset.id);
      setPresetNameInput("");
    } catch (err) {
      setPreviewErr(err instanceof Error ? err.message : "保存预设失败");
    } finally {
      setSavingPreset(false);
    }
  };

  const handleApplyPreset = (preset: UserTonePreset) => {
    const next: TonePreviewPayload = {
      ...params,
      ...preset.params,
      riff_style: params.riff_style,
    };
    setActivePresetId(preset.id);
    setParams(next);
    scheduleLiveUpdate(next, false);
  };

  const handleDeletePreset = async (presetId: string) => {
    try {
      const res = await deleteUserPresetApi(presetId);
      setPresets(res.presets);
      if (activePresetId === presetId) setActivePresetId(null);
    } catch (err) {
      setPreviewErr(err instanceof Error ? err.message : "删除预设失败");
    }
  };

  const currentClipMeta = RIFF_CLIPS.find((c) => c.id === params.riff_style) ?? RIFF_CLIPS[0];
  const currentPickup =
    PICKUP_OPTIONS.find((p) => p.id === params.pickup_position) ?? PICKUP_OPTIONS[4];
  const currentBoost =
    BOOST_TYPES.find((b) => b.id === params.boost_type) ?? BOOST_TYPES[0];
  const currentVoicing =
    VOICING_OPTIONS.find((v) => v.id === params.amp_voicing) ?? VOICING_OPTIONS[0];

  // Dynamic inspector card content for whichever effect in the 7-stage chain is selected
  const inspector = useMemo(() => {
    switch (selectedNode) {
      case "guitar":
        return {
          step: "01",
          category: "声源输入 · 拾音器与琴体电路",
          title: `电吉他本体 · ${currentPickup.label}`,
          active: true,
          whatItDoes: currentPickup.toneDesc,
          liveStatus: `Volume ${params.guitar_volume.toFixed(1)}（${
            params.guitar_volume < 6.5 ? "关小音量可让过载自然变清音" : "满载输出，动态与推力最足"
          }） · Tone ${params.guitar_tone.toFixed(1)}（${
            params.guitar_tone < 5.5 ? "高频滚降，音色偏爵士暗暖" : "高频通透，拨弦细节清晰"
          }）`,
          aiReason: `本段推荐切至「${
            PICKUP_OPTIONS.find((p) => p.id === recipe.guitar.pickup_position)?.label ?? "琴桥档"
          }」，音量 ${recipe.guitar.volume.toFixed(0)}、音色 ${recipe.guitar.tone.toFixed(0)}。`,
          orderTip: "信号链起点：拾音器档位决定原始谐波比例，放在最前端直接影响后续过载颗粒感。",
        };
      case "comp":
        return {
          step: "02",
          category: "动态处理 · Compressor",
          title: "压缩效果器 (Compressor)",
          active: params.comp_enabled,
          whatItDoes:
            "自动压低重拨时过响的峰值、同时抬高轻拨与尾音音量，让分解和弦粒粒均匀，Funk 切音更有紧凑「弹跳感」，并延长清音延音。",
          liveStatus: params.comp_enabled
            ? `已开启 · 压缩量 ${params.comp_amount.toFixed(1)}/10（${
                params.comp_amount >= 6.5 ? "强压缩，颗粒紧凑" : "温和压缩，保留触弦自然感"
              }）`
            : "已旁通 (Bypass) · 完整保留右手轻重拨弦原始动态",
          aiReason: recipe.compressor.reason,
          orderTip: "放在过载与箱头之前：先稳住干琴动态再进失真；高增益失真本身已有强压缩感，通常可关闭以免放大底噪。",
        };
      case "boost":
        return {
          step: "03",
          category: "前级激励 · Boost / Overdrive",
          title: `推子 / 过载 (${currentBoost.label})`,
          active: params.boost_enabled,
          whatItDoes: currentBoost.effectDesc,
          liveStatus: params.boost_enabled
            ? `已开启 · Drive ${params.boost_drive.toFixed(1)} / Level ${params.boost_level.toFixed(1)}（用高 Level + 低 Drive 推箱头是最经典摇滚手法）`
            : "已旁通 (Bypass) · 吉他信号直进箱头前级",
          aiReason: recipe.boost.reason,
          orderTip: "紧贴音箱箱头前级之前：先把低频淤泥切干净、抬高中频再撞击箱头失真，声音紧实不糊。",
        };
      case "amp":
        return {
          step: "04",
          category: "核心发声 · Amp Head + 4×12 Cab IR",
          title: `箱头与箱体 · ${currentVoicing.label}`,
          active: true,
          whatItDoes: currentVoicing.effectDesc,
          liveStatus: `Gain ${params.amp_gain.toFixed(1)}：${describeGainLevel(params.amp_gain)} ｜ EQ：${describeEqBalance(params.bass, params.mid, params.treble)}`,
          aiReason: recipe.amp.eq_reason,
          orderTip: "信号链核心：决定音色 70% 性格；电子管过载削波后经过 4×12 吉他箱体扬声器卷积滤除刺耳毛刺。",
        };
      case "chorus":
        return {
          step: "05",
          category: "周边调制 · Modulation",
          title: "立体声合唱 (Stereo Chorus)",
          active: params.chorus_enabled,
          whatItDoes:
            "把原音复制出极轻微延时与音高微颤的左右双声道叠加，制造波光粼粼、宽广梦幻的 80s 流行 / City Pop / 日摇清音质感。",
          liveStatus: params.chorus_enabled
            ? "已开启 · 经典双声道反相 LFO 宽广合唱"
            : "已旁通 (Bypass) · 保持干脆集中的单琴结像",
          aiReason: recipe.modulation.reason,
          orderTip: "放在箱头之后、延迟之前：让箱头失真先成型再做立体声加宽，避免合唱被失真搅浑。",
        };
      case "delay":
        return {
          step: "06",
          category: "时间回声 · Delay",
          title: "节拍延迟 (Delay)",
          active: params.delay_enabled,
          whatItDoes:
            "按设定的毫秒间隔重复你弹出的音符，增加 Solo 歌唱延展感与后摇/英伦摇滚的节奏层次（常见 300–450ms 对应四分/附点八分音符）。",
          liveStatus: params.delay_enabled
            ? `已开启 · 间隔 ${params.delay_ms.toFixed(0)} ms / 混合度 ${params.delay_mix.toFixed(1)}/10`
            : "已旁通 (Bypass) · 节奏切音干净利落无拖尾",
          aiReason: recipe.delay.reason,
          orderTip: "放在箱头后、混响前：让清晰的回声先产生，再统一进入混响空间，避免每次回声越滚越糊。",
        };
      case "reverb":
        return {
          step: "07",
          category: "空间残响 · Reverb",
          title: `空间混响 (${recipe.reverb.type || "Room/Plate"} Reverb)`,
          active: params.reverb_enabled,
          whatItDoes:
            "模拟真实房间、弹簧或大厅的墙壁反射声，给干涩的直录电吉他赋予空气感与纵深空间（开太大在高速闷音时会变浑浊）。",
          liveStatus: params.reverb_enabled
            ? `已开启 · 湿声比例 ${params.reverb_mix.toFixed(1)}/10（${
                params.reverb_mix >= 5.5 ? "宽阔氛围空间" : "自然空气润色"
              }）`
            : "已旁通 (Bypass) · 极干贴脸的录音室直听感",
          aiReason: recipe.reverb.reason,
          orderTip: "信号链最末端：把前面所有拾音器、箱头与延迟融进同一个真实声学空间。",
        };
    }
  }, [selectedNode, currentPickup, currentBoost, currentVoicing, params, recipe]);

  const renderChainCable = (activeNext: boolean) => (
    <div className={`chain-cable ${activeNext ? "is-live" : "is-bypass"}`} aria-hidden="true">
      <span className="cable-line" />
      <span className="cable-arrow">▶</span>
    </div>
  );

  return (
    <section className="rack-section">
      <div className="rack-header">
        <div className="rack-title-group">
          <h3 className="section-heading">可视化效果器信号链与干琴试听</h3>
          <span className="rack-hint">
            {playing
              ? rendering
                ? "正在实时更新音色…"
                : "试听中 · 拖动旋钮或开关单块即时生效，点击任意效果器查看原理标注"
              : "按真实吉他信号顺序串联（01→07），点击单块可开关旁通并查看效果说明"}
          </span>
        </div>
        <div className="rack-actions">
          <button
            type="button"
            className={`btn-ghost compact ${loopEnabled ? "is-loop-on" : ""}`}
            onClick={() => setLoopEnabled((v) => !v)}
            title="开启后将循环播放试听片段，方便边听边拧旋钮"
          >
            <Repeat size={13} />
            <span>{loopEnabled ? "循环开" : "单次"}</span>
          </button>
          <button
            type="button"
            className="btn-ghost compact"
            onClick={handleReset}
            title="恢复当前段落推荐刻度"
          >
            <RotateCcw size={14} />
            <span>还原推荐</span>
          </button>
          <button
            type="button"
            className={`compact ${playing ? "btn-primary" : "btn-secondary"}`}
            onClick={handleTogglePlay}
            disabled={rendering && !playing}
          >
            {playing ? <Square size={14} /> : <Play size={14} />}
            <span>{rendering && !playing ? "渲染中…" : playing ? "停止试听" : "试听当前效果链"}</span>
          </button>
        </div>
      </div>

      {/* Multi-clip audition selector bar */}
      <div className="audition-clip-bar" role="group" aria-label="试听干琴片段选择">
        <span className="clip-bar-label">真人实录片段</span>
        <div className="clip-pills">
          {RIFF_CLIPS.filter((c) => c.id !== "song_guitar" || Boolean(resultId)).map((clip) => (
            <button
              key={clip.id}
              type="button"
              className={`clip-pill ${params.riff_style === clip.id ? "is-active" : ""}`}
              onClick={() => patch({ riff_style: clip.id }, true)}
              title={clip.desc}
            >
              {clip.label}
            </button>
          ))}
        </div>
        <span className="clip-desc-note">{currentClipMeta.desc}</span>
      </div>

      {/* User Saved Tone Presets Bar */}
      <div className="user-presets-bar">
        <span className="clip-bar-label">我的音色预设</span>
        <form className="preset-save-form" onSubmit={handleSavePreset}>
          <input
            type="text"
            className="preset-name-input"
            value={presetNameInput}
            maxLength={40}
            onChange={(e) => setPresetNameInput(e.target.value)}
            placeholder="输入名称保存当前 7 级旋钮..."
            aria-label="新音色预设名称"
          />
          <button
            type="submit"
            className="btn-ghost compact"
            disabled={savingPreset || !presetNameInput.trim()}
          >
            <BookmarkPlus size={13} />
            <span>{savingPreset ? "保存中…" : "保存预设"}</span>
          </button>
        </form>
        <div className="preset-pill-list">
          {presets.length === 0 ? (
            <span className="preset-empty-hint">暂未保存个人预设（调好旋钮后可随时保存复用）</span>
          ) : (
            presets.map((pr) => (
              <div
                key={pr.id}
                className={`preset-chip ${activePresetId === pr.id ? "is-active" : ""}`}
              >
                <button
                  type="button"
                  className="preset-chip-load"
                  onClick={() => handleApplyPreset(pr)}
                  title={pr.song_hint ? `源自: ${pr.song_hint}` : "点击加载该预设旋钮"}
                >
                  {pr.name}
                </button>
                <button
                  type="button"
                  className="preset-chip-del"
                  onClick={() => handleDeletePreset(pr.id)}
                  title="删除该预设"
                  aria-label={`删除预设 ${pr.name}`}
                >
                  <Trash2 size={11} />
                </button>
              </div>
            ))
          )}
        </div>
      </div>

      {previewErr && <div className="inline-error">{previewErr}</div>}

      {/* 7-Stage Visual Signal Chain (Input -> Dynamics -> Drive -> Amp/Cab -> Mod -> Delay -> Reverb) */}
      <div className="pedal-chain visual-chain">
        {/* 01. GUITAR PICKUP */}
        <div
          className={`pedal-box pedal-guitar pedal-active ${selectedNode === "guitar" ? "is-inspected" : ""}`}
          onClick={() => setSelectedNode("guitar")}
        >
          <div className="pedal-stage-bar">
            <span className="stage-num mono">01</span>
            <span className="stage-role">声源输入</span>
          </div>
          <div className="pedal-top">
            <span className="led led-on" />
            <span className="pedal-name">GUITAR</span>
            <span className="pedal-tag">{currentPickup.short}档</span>
          </div>
          <div className="pickup-switch-grid" role="radiogroup" aria-label="拾音器档位切换">
            {PICKUP_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                role="radio"
                aria-checked={params.pickup_position === opt.id}
                className={`pickup-pos-btn ${params.pickup_position === opt.id ? "is-selected" : ""}`}
                onClick={(e) => {
                  e.stopPropagation();
                  setSelectedNode("guitar");
                  patch({ pickup_position: opt.id });
                }}
                title={`${opt.label}：${opt.toneDesc}`}
              >
                {opt.short}
              </button>
            ))}
          </div>
          <div className="knob-row" onClick={(e) => e.stopPropagation()}>
            <RotaryKnob
              label="Volume"
              value={params.guitar_volume}
              onChange={(v) => {
                setSelectedNode("guitar");
                patch({ guitar_volume: v });
              }}
            />
            <RotaryKnob
              label="Tone"
              value={params.guitar_tone}
              onChange={(v) => {
                setSelectedNode("guitar");
                patch({ guitar_tone: v });
              }}
            />
          </div>
          <div className="pedal-effect-caption">决定底色明暗与输入推力</div>
        </div>

        {renderChainCable(params.comp_enabled)}

        {/* 02. COMPRESSOR */}
        <div
          className={`pedal-box ${params.comp_enabled ? "pedal-active" : "pedal-bypass"} ${selectedNode === "comp" ? "is-inspected" : ""}`}
          onClick={() => setSelectedNode("comp")}
        >
          <div className="pedal-stage-bar">
            <span className="stage-num mono">02</span>
            <span className="stage-role">动态控制</span>
          </div>
          <div className="pedal-top">
            <button
              type="button"
              className="pedal-toggle"
              onClick={(e) => {
                e.stopPropagation();
                setSelectedNode("comp");
                patch({ comp_enabled: !params.comp_enabled });
              }}
              title="点击开关压缩效果器"
            >
              <span className={`led ${params.comp_enabled ? "led-on" : "led-off"}`} />
              <span className="pedal-name">COMP</span>
            </button>
            <span className="pedal-tag">{params.comp_enabled ? "开启" : "旁通"}</span>
          </div>
          <div className="knob-row" onClick={(e) => e.stopPropagation()}>
            <RotaryKnob
              label="压缩量"
              value={params.comp_amount}
              disabled={!params.comp_enabled}
              onChange={(v) => {
                setSelectedNode("comp");
                patch({ comp_amount: v });
              }}
            />
          </div>
          <div className="pedal-effect-caption">稳住拨弦力度 · 增延音</div>
        </div>

        {renderChainCable(params.boost_enabled)}

        {/* 03. BOOST / OVERDRIVE */}
        <div
          className={`pedal-box pedal-boost ${params.boost_enabled ? "pedal-active" : "pedal-bypass"} ${selectedNode === "boost" ? "is-inspected" : ""}`}
          onClick={() => setSelectedNode("boost")}
        >
          <div className="pedal-stage-bar">
            <span className="stage-num mono">03</span>
            <span className="stage-role">前级激励</span>
          </div>
          <div className="pedal-top">
            <button
              type="button"
              className="pedal-toggle"
              onClick={(e) => {
                e.stopPropagation();
                setSelectedNode("boost");
                patch({ boost_enabled: !params.boost_enabled });
              }}
              title="点击开关前级推子/过载"
            >
              <span className={`led ${params.boost_enabled ? "led-on" : "led-off"}`} />
              <span className="pedal-name">BOOST</span>
            </button>
            <select
              className="pedal-inline-select"
              value={params.boost_type}
              disabled={!params.boost_enabled}
              onClick={(e) => e.stopPropagation()}
              onChange={(e) => {
                setSelectedNode("boost");
                patch({ boost_type: e.target.value as TonePreviewPayload["boost_type"] });
              }}
              aria-label="过载/推子类型"
            >
              {BOOST_TYPES.map((bt) => (
                <option key={bt.id} value={bt.id}>
                  {bt.label}
                </option>
              ))}
            </select>
          </div>
          <div className="knob-row" onClick={(e) => e.stopPropagation()}>
            <RotaryKnob
              label="Drive"
              value={params.boost_drive}
              disabled={!params.boost_enabled}
              onChange={(v) => {
                setSelectedNode("boost");
                patch({ boost_drive: v });
              }}
            />
            <RotaryKnob
              label="Level"
              value={params.boost_level}
              disabled={!params.boost_enabled}
              onChange={(v) => {
                setSelectedNode("boost");
                patch({ boost_level: v });
              }}
            />
          </div>
          <div className="pedal-effect-caption">收紧低频 · 推中频穿透</div>
        </div>

        {renderChainCable(true)}

        {/* 04. AMP HEAD + CAB */}
        <div
          className={`pedal-box pedal-amp pedal-active ${selectedNode === "amp" ? "is-inspected" : ""}`}
          onClick={() => setSelectedNode("amp")}
        >
          <div className="pedal-stage-bar">
            <span className="stage-num mono">04</span>
            <span className="stage-role">箱头 + 4×12 箱体（核心）</span>
          </div>
          <div className="pedal-top">
            <span className="led led-on" />
            <span className="pedal-name">AMP HEAD</span>
            <select
              className="pedal-inline-select"
              value={params.amp_voicing}
              onClick={(e) => e.stopPropagation()}
              onChange={(e) => {
                setSelectedNode("amp");
                patch({ amp_voicing: e.target.value as PreviewAmpVoicing });
              }}
              aria-label="箱头音色类型"
            >
              {VOICING_OPTIONS.map((vo) => (
                <option key={vo.id} value={vo.id}>
                  {vo.label}
                </option>
              ))}
            </select>
          </div>
          <div className="knob-row" onClick={(e) => e.stopPropagation()}>
            <RotaryKnob
              label="Gain"
              value={params.amp_gain}
              onChange={(v) => {
                setSelectedNode("amp");
                patch({ amp_gain: v });
              }}
            />
            <RotaryKnob
              label="Bass 低"
              value={params.bass}
              onChange={(v) => {
                setSelectedNode("amp");
                patch({ bass: v });
              }}
            />
            <RotaryKnob
              label="Mid 中"
              value={params.mid}
              onChange={(v) => {
                setSelectedNode("amp");
                patch({ mid: v });
              }}
            />
            <RotaryKnob
              label="Treble 高"
              value={params.treble}
              onChange={(v) => {
                setSelectedNode("amp");
                patch({ treble: v });
              }}
            />
          </div>
          <div className="pedal-effect-caption">决定清音/失真度与三段频响</div>
        </div>

        {renderChainCable(params.chorus_enabled)}

        {/* 05. CHORUS */}
        <div
          className={`pedal-box pedal-compact ${params.chorus_enabled ? "pedal-active" : "pedal-bypass"} ${selectedNode === "chorus" ? "is-inspected" : ""}`}
          onClick={() => setSelectedNode("chorus")}
        >
          <div className="pedal-stage-bar">
            <span className="stage-num mono">05</span>
            <span className="stage-role">周边调制</span>
          </div>
          <div className="pedal-top">
            <button
              type="button"
              className="pedal-toggle"
              onClick={(e) => {
                e.stopPropagation();
                setSelectedNode("chorus");
                patch({ chorus_enabled: !params.chorus_enabled });
              }}
              title="点击开关立体声合唱"
            >
              <span className={`led ${params.chorus_enabled ? "led-on" : "led-off"}`} />
              <span className="pedal-name">CHORUS</span>
            </button>
          </div>
          <div className="pedal-switch-body">
            <button
              type="button"
              className={`stomp-footswitch ${params.chorus_enabled ? "is-on" : ""}`}
              onClick={(e) => {
                e.stopPropagation();
                setSelectedNode("chorus");
                patch({ chorus_enabled: !params.chorus_enabled });
              }}
            >
              {params.chorus_enabled ? "ON · 立体加宽" : "BYPASS"}
            </button>
          </div>
          <div className="pedal-effect-caption">双声道微颤 · 梦幻感</div>
        </div>

        {renderChainCable(params.delay_enabled)}

        {/* 06. DELAY */}
        <div
          className={`pedal-box pedal-delay ${params.delay_enabled ? "pedal-active" : "pedal-bypass"} ${selectedNode === "delay" ? "is-inspected" : ""}`}
          onClick={() => setSelectedNode("delay")}
        >
          <div className="pedal-stage-bar">
            <span className="stage-num mono">06</span>
            <span className="stage-role">时间回声</span>
          </div>
          <div className="pedal-top">
            <button
              type="button"
              className="pedal-toggle"
              onClick={(e) => {
                e.stopPropagation();
                setSelectedNode("delay");
                patch({ delay_enabled: !params.delay_enabled });
              }}
              title="点击开关延迟效果器"
            >
              <span className={`led ${params.delay_enabled ? "led-on" : "led-off"}`} />
              <span className="pedal-name">DELAY</span>
            </button>
            <span className="pedal-tag">{params.delay_enabled ? `${params.delay_ms}ms` : "旁通"}</span>
          </div>
          <div className="knob-row" onClick={(e) => e.stopPropagation()}>
            <RotaryKnob
              label="Time ms"
              value={params.delay_ms}
              min={100}
              max={750}
              step={10}
              disabled={!params.delay_enabled}
              onChange={(v) => {
                setSelectedNode("delay");
                patch({ delay_ms: v });
              }}
            />
            <RotaryKnob
              label="Mix"
              value={params.delay_mix}
              disabled={!params.delay_enabled}
              onChange={(v) => {
                setSelectedNode("delay");
                patch({ delay_mix: v });
              }}
            />
          </div>
          <div className="pedal-effect-caption">节拍回声 · 增强 Solo 层次</div>
        </div>

        {renderChainCable(params.reverb_enabled)}

        {/* 07. REVERB */}
        <div
          className={`pedal-box pedal-compact ${params.reverb_enabled ? "pedal-active" : "pedal-bypass"} ${selectedNode === "reverb" ? "is-inspected" : ""}`}
          onClick={() => setSelectedNode("reverb")}
        >
          <div className="pedal-stage-bar">
            <span className="stage-num mono">07</span>
            <span className="stage-role">空间残响</span>
          </div>
          <div className="pedal-top">
            <button
              type="button"
              className="pedal-toggle"
              onClick={(e) => {
                e.stopPropagation();
                setSelectedNode("reverb");
                patch({ reverb_enabled: !params.reverb_enabled });
              }}
              title="点击开关混响效果器"
            >
              <span className={`led ${params.reverb_enabled ? "led-on" : "led-off"}`} />
              <span className="pedal-name">REVERB</span>
            </button>
            <span className="pedal-tag">{params.reverb_enabled ? "开启" : "旁通"}</span>
          </div>
          <div className="knob-row" onClick={(e) => e.stopPropagation()}>
            <RotaryKnob
              label="Mix"
              value={params.reverb_mix}
              disabled={!params.reverb_enabled}
              onChange={(v) => {
                setSelectedNode("reverb");
                patch({ reverb_mix: v });
              }}
            />
          </div>
          <div className="pedal-effect-caption">真实空间空气感与尾音</div>
        </div>
      </div>

      {/* Live Effect Annotation & Inspector Panel (updates immediately as user clicks pedals or turns knobs!) */}
      <div className="chain-inspector-card">
        <div className="inspector-head">
          <div className="inspector-title-row">
            <span className="inspector-step mono">STEP {inspector.step}</span>
            <span className="inspector-cat">{inspector.category}</span>
            <strong className="inspector-name">{inspector.title}</strong>
            <span className={`inspector-state ${inspector.active ? "is-on" : "is-off"}`}>
              {inspector.active ? "信号接入中" : "已旁通 (Bypass)"}
            </span>
          </div>
          <span className="inspector-order-tip">
            <Info size={12} style={{ marginRight: 4, verticalAlign: "-2px" }} />
            {inspector.orderTip}
          </span>
        </div>
        <div className="inspector-grid">
          <div className="inspector-col">
            <span className="inspector-label">这个效果器有什么用？</span>
            <p>{inspector.whatItDoes}</p>
          </div>
          <div className="inspector-col">
            <span className="inspector-label">当前旋钮实时听感</span>
            <p>{inspector.liveStatus}</p>
          </div>
          <div className="inspector-col">
            <span className="inspector-label">本段 AI 实测调参依据</span>
            <p>{inspector.aiReason}</p>
          </div>
        </div>
      </div>
    </section>
  );
};
