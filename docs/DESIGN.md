# 电吉他音色分析与调参助手 — 系统架构与设计方案

> 本文档整理自项目前期方案评审，作为 MVP 及后续迭代的架构基线。

---

## 1. 产品定位与核心价值

面向电吉他初学者，解决“听得出一首歌好听，但不知道自己手头的琴、音箱或综合效果器该怎么调出类似音色”的痛点。

**核心差异化：**
1. **任意本地 MP3 / MP4 拖拽解析**：不依赖“按歌名查库”，支持伴奏、冷门曲及 B 站/YouTube 翻弹教学视频。
2. **时间轴多段落自动拆解**：区分前奏清音、主歌轻过载、副歌节奏、高增益 Solo 等不同时间段的音色变化。
3. **白盒调参教学 + 设备翻译**：不仅给出通用效果链刻度（拾音器档位、压缩、Boost/过载/失真、箱头、三段 EQ、延迟/混响）与原理解释，还能按用户自己的设备（单/双线圈、入门综合效果器、练习音箱等）自动翻译调法。
4. **音画双模态联动（MP4 谱面增强）**：若拖入的 MP4 自带滚动六线谱，自动裁剪时间轴同步高清谱面切片，并提取调弦/BPM/段落/文字标注反哺音色分析。
5. **听感建立闭环**：免费附带“消吉他伴奏”用于跟弹，并提供内置“旋钮实时试听器”，让初学者拧虚拟旋钮时立刻听出压缩、Boost、EQ 的听感差异。

---

## 2. 技术栈选型

基于「核心算法高度可控（Python）+ AI 友好现代前端（React + TS）+ 未来跨桌面与移动端（Tauri 2）」的原则确定如下栈：

| 层级 | 技术选型 | 说明 |
| :--- | :--- | :--- |
| **桌面/移动端外壳** | **Tauri 2** | 体积小、内存低，一套前端可打包 Windows / macOS / iOS / Android（Phase 3 引入） |
| **前端界面** | **React + TypeScript + Vite + Tailwind CSS** | AI 协同开发质量最高，音频波形（`wavesurfer.js`）与 UI 组件生态最丰富 |
| **后端服务** | **Python 3.12 + FastAPI** | 本地/云端可无缝切换；本地直接调用 RTX 4060 CUDA 加速 |
| **音频分离与解码** | **FFmpeg + Demucs (`htdemucs_6s`)** | 分离独立 `guitar` 轨，同时生成无吉他伴奏轨（Backing Track） |
| **DSP 与效果器合成** | **librosa / scipy + Spotify `pedalboard` + NAM/IR** | 提取物理声学特征，并程序化渲染基准音色库与实时旋钮试听 |
| **音色向量检索** | **CLAP / OpenL3 + FAISS / SQLite** | 结合语义音频向量与 DSP 特征检索最接近的音色原型 |
| **视频谱面提取 (Level 1)** | **OpenCV + 轻量 OCR / 可选 VLM** | 谱面区域定位、翻页去重裁剪、调弦/和弦/文字标注提取 |
| **讲解与翻译引擎** | **本地规则引擎 + 可选 LLM 接口** | 默认离线零成本、确定性输出；支持接入 Gemini / OpenAI / Ollama 增强教学问答 |

---

## 3. 总体架构与双模态数据流

```mermaid
flowchart LR
    U["用户拖拽 MP3 / MP4"] --> FE["React + Vite 前端<br/>(Phase 3 套 Tauri 2 壳)"]
    FE -->|"文件 + 用户设备档案"| API["Python FastAPI 引擎"]

    subgraph AudioPipeline["音频分析流水线 (Phase 1)"]
        A1["FFmpeg 音频解码"] --> A2["Demucs 6-Stem 分离<br/>guitar.wav + backing.wav"]
        A2 --> A3["音色突变分段<br/>Novelty / Change-Point"]
        A3 --> A4["DSP 特征 + CLAP 向量<br/>+ 轻量乐理 (BPM/调性/形态)"]
    end

    subgraph VideoPipeline["视频谱面流水线 Level 1 (Phase 2, 仅 MP4)"]
        V1["OpenCV 六线谱区域检测"] --> V2["翻页去重抽关键帧"]
        V2 --> V3["裁剪时间轴同步谱面图<br/>+ OCR 提取调弦/段落/P.M./备注"]
    end

    API --> A1
    API --> V1
    A4 --> FUSE["跨模态融合 + 音色库检索与偏差微调"]
    V3 --> FUSE
    DB[("合成基准音色库<br/>含分离域校准指纹 + 旋钮真值")] <--> FUSE
    FUSE --> AD["设备翻译层 & 解释引擎<br/>(本地规则 + 可选 LLM)"]
    AD -->|"结构化 JSON + 分离音轨 + 谱面切片"| FE
```

---

## 4. 核心数据结构设计（Schema 草案）

### 4.1 标准化音色配方（Canonical Tone Recipe）
每一段音频时间区间对应一份与具体品牌解耦的标准化配方：

```json
{
  "segment_id": "seg_02",
  "start_sec": 28.4,
  "end_sec": 65.0,
  "label": "副歌节奏 · 紧实英伦过载",
  "playing_context": {
    "texture": "power_chord_strumming",
    "palm_mute_detected": true,
    "bpm": 128,
    "key_hint": "E minor"
  },
  "matched_anchor": {
    "anchor_id": "marshall_jcm800_ts_boost",
    "confidence": 0.86,
    "style_tags": ["日系摇滚", "经典英伦摇滚", "节奏吉他"]
  },
  "signal_chain": {
    "guitar": {
      "pickup_position": "bridge",
      "volume": 10,
      "tone": 8
    },
    "compressor": {
      "enabled": false,
      "level": 0,
      "reason": "当前过载与箱头失真已提供足够自然压缩，额外大压缩会放大底噪。"
    },
    "boost_overdrive": {
      "enabled": true,
      "type": "mid_boost_ts",
      "drive": 2.5,
      "tone": 6.5,
      "level": 8.0,
      "reason": "低频收紧且中频 800Hz 突出，典型推子推过载箱头特征。"
    },
    "amp": {
      "voicing": "british_crunch",
      "gain": 6.5,
      "bass": 4.5,
      "mid": 6.5,
      "treble": 7.0,
      "presence": 6.0
    },
    "modulation": {
      "enabled": false,
      "type": null,
      "depth": 0
    },
    "delay": {
      "enabled": false,
      "mix": 0,
      "subdivision": null
    },
    "reverb": {
      "enabled": true,
      "type": "room",
      "mix": 2.0
    }
  }
}
```

### 4.2 用户设备档案（User Gear Profile）
用于驱动**设备翻译层**自动生成补偿参数与降级方案：

```json
{
  "guitar_pickup_config": "SSS",
  "gear_type": "entry_multi_fx",
  "gear_model_hint": "NUX MG-300",
  "available_blocks": ["comp", "od_boost", "amp", "eq", "delay", "reverb"]
}
```

*示例翻译规则*：目标原型偏向双线圈琴桥（Humbucker Bridge），而用户配置为单线圈（SSS）→ 自动建议“切到琴桥档或琴桥+中间降噪档、音箱 Gain 额外 `+1.0`、Treble `-1.0`、Bass `+0.5`”。

---

## 5. 音色分析与「分离域校准」基准库方案

### 5.1 关键声学指标与参数映射
* **压缩（Compression）**：波峰因数（Crest Factor）、瞬态上升斜率（Onset Attack）、动态范围（LRA），结合演奏形态（扫弦 vs 分解 vs 单音）综合判定。
* **增益与 Boost**：谐波丰富度、频谱平坦度（Spectral Flatness）、延音衰减曲线；若增益提升同时伴随低频（<150Hz）收紧与中频（700Hz–1.2kHz）凸起，触发 **Mid-Boost / TS 推子**建议。
* **高低频（3-Band EQ）**：长期平均频谱（LTAS）按吉他频段分区（低频 `80–250Hz`、中频 `250Hz–2kHz`、高频 `2k–5.5kHz`、临场度 `>5.5kHz`），与基准原型频谱做差值映射。
* **周边与空间效果**：乐句间隙尾音衰减（RT60 估计）→ Reverb；包络自相关结合 BPM → Delay 节拍；频谱周期摆动 → Chorus/Phaser/Tremolo。

### 5.2 合成基准音色库与校准流程
1. 准备少量覆盖单/双线圈、扫弦/分解/强力和弦/Solo 的高质量干琴（DI）素材。
2. 用 Python `pedalboard` + 开源箱头/箱体模拟（NAM / IR）批量渲染 **50~80 种经典音色原型**，记录 100% 准确的旋钮真值。
3. **分离域校准**：将渲染出的合成吉他混入标准鼓/贝斯伴奏，再经 **Demucs** 分离回吉他轨，提取分离后的 DSP 特征与音频向量入库，消除“纯干声”与“分轨后音色”之间的分布偏移。

---

## 6. 项目目录结构规划

```text
f:\guitar\
├── docs/
│   └── DESIGN.md               # 本架构设计文档
├── backend/                    # Python 3.12 + FastAPI 音频与视频解析引擎
│   ├── app/
│   │   ├── api/                # REST / SSE 任务进度与解析接口
│   │   ├── audio/              # FFmpeg 解码、Demucs 分轨、分段、DSP 特征提取
│   │   ├── video/              # OpenCV 六线谱检测、翻页去重、OCR 元数据 (Phase 2)
│   │   ├── tone_db/            # 合成基准库生成脚本、向量索引与检索匹配
│   │   ├── adapter/            # 设备翻译层、降级映射与规则/LLM 讲解器
│   │   └── schemas/            # Pydantic 数据模型
│   ├── data/                   # DI 干琴素材、基准音色库索引、本地分析缓存
│   ├── tests/                  # 算法盲测与单元测试
│   └── requirements.txt
└── frontend/                   # React + TypeScript + Vite (Phase 3 接入 src-tauri/)
    ├── src/
    │   ├── components/         # 拖拽区、波形时间轴、效果链旋钮卡片、谱面同步区、旋钮试听器
    │   ├── stores/             # 状态管理 (Zustand)
    │   └── api/                # 后端通信客户端
    └── package.json
```

---

## 7. 分阶段落地路线图

* **Phase 1（音频算法原型验证）**
  * 补齐本机 FFmpeg 与 Python 3.12 CUDA 虚拟环境（RTX 4060 加速）。
  * 跑通 `MP3/MP4 → Demucs 分轨 → 自动音色分段 → DSP 特征提取`。
  * 构建首批 25~30 个核心合成基准音色原型并完成真实歌曲盲测调优。
* **Phase 2（API 服务 + 设备翻译 + 视频谱面 Level 1）**
  * 封装 FastAPI 异步任务与进度推送接口。
  * 实现标准化音色配方、设备翻译规则引擎、轻量乐理（BPM/调性/和弦）。
  * 接入 MP4 六线谱区域裁剪同步与画面文字 OCR 交叉校验。
* **Phase 3（React 交互前端 + Tauri 2 桌面端 MVP）**
  * 完成彩色分段波形、三轨切换试听（原曲/纯吉他/消音伴奏）、谱面同步、效果链卡片与内置旋钮试听器。
  * 安装 Rust 工具链并打包 Tauri 2 Windows 桌面客户端。
* **Phase 4（V2 演进）**
  * 可选 LLM 教学问答增强。
  * 结构化可编辑六线谱还原（OTR + `alphaTab`）。
  * 声卡/麦克风实弹 Tone Check 对比与 Tauri Mobile 移动端适配。
