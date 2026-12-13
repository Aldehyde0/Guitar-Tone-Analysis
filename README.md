# ToneCraft — 电吉他音色分析与同步六线谱工作台

ToneCraft 是一款面向电吉他学习者的本地桌面工作台（**React + Tauri 2 + Python**），支持音色分段推导、实时 7 级效果器链试听、多轨分轨台、基于 OpenCV 的视频同步六线谱提取与打印 PDF 导出，以及 Guitar Pro (`.gp5`) 乐谱生成。

## 两种运行档位

### 1. 基础轻量版（Lite · 仅基础 OpenCV + DSP，零 PyTorch / 零大模型）
适合普通笔记本和直接克隆运行，依赖小、纯 CPU 即可流畅运行：
- **OpenCV 视频六线谱提取**：自动定位视频中 6 线谱区域、去重抽页、检测小节线并输出 BPM 同步动态播放红线
- **白底 A4 练习谱 PDF 导出**：自动反转深色谱面、去噪并标注段落音色切换点
- **ToneRouter v2.1 音色路由与 7 级效果器链**：支持 5 档拾音器建模、6 首真人 Telecaster DI 试听与旋钮实时听感预览
- **Web Audio 采样级多轨分轨台**：60fps GPU 播放线、A-B 自由复读、节拍器与变速不变调练琴
- **纯音频转 `.gp5`**：基于 `librosa` + 6 弦指法动态规划 + `PyGuitarPro`，4 秒导出可编辑 `.gp5`

### 2. 高精 AI 扩展版（Optional Pro AI · 建议 RTX GPU）
在基础版之上，直接双击根目录的 **[`install_ai_addons.cmd`](install_ai_addons.cmd)**（支持交互选择模块 + 自动检测 NVIDIA CUDA + 国内 HF 镜像加速与断点续传），或手动安装 `backend/requirements-ai.txt`：
- **BS-RoFormer 两阶段级联 6 轨高精分离**（人声 / 鼓组 / 贝斯 / 吉他 / 钢琴 / 其他）
- **本地 Qwen2.5-VL-3B 视觉识谱转 `.gp5`**（纯离线 4-bit NF4 量化）

---

## 快速启动（轻量版）

### 1. 安装后端（仅基础 OpenCV + DSP）
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lite.txt
python run_server.py
```

### 2. 启动前端工作台（Web 预览）
```bash
cd frontend
npm install
npm run dev
```
打开 `http://127.0.0.1:5173`。

### 3. 打包独立桌面应用（Tauri 2）
> 注意：请务必使用 `npx tauri build`（内置 `custom-protocol` 嵌入前端资源），不要直接运行裸 `cargo build --release`。
```bash
cd frontend
npm install
npx tauri build --no-bundle
# 产物位于: frontend/src-tauri/target/release/tonecraft.exe (~3.1 MB)
```

---

## 仓库核心目录结构（精简打包清单）

```text
ToneCraft/
├── .gitignore
├── README.md
├── install_ai_addons.cmd            # Windows 一键下载安装高精 AI 扩展脚本
├── start_dev.ps1
├── backend/
│   ├── requirements-lite.txt          # 基础 OpenCV + DSP 轻量依赖（推荐）
│   ├── requirements-ai.txt            # 可选：BS-RoFormer / Qwen2.5-VL 扩展依赖
│   ├── run_server.py                  # FastAPI 本地服务端入口
│   ├── analyze_cli.py                 # 命令行分析入口
│   ├── extract_tabs_cli.py            # 基础 OpenCV 视频提谱 CLI
│   ├── app/
│   │   ├── server.py                  # 硬化安全中间件 + REST API
│   │   ├── pipeline.py                # 音色分段分析主流程
│   │   ├── audio/                     # DSP 特征 / 效果器试听 / 纯音频转 GP5 / 分轨
│   │   ├── tone_db/                   # ToneRouter v2.1 / 音色指纹库 / 8 风格分类
│   │   ├── adapter/                   # 拾音器与综合效果器参数翻译
│   │   ├── video/                     # 基础 OpenCV 提谱 / 小节线 / 白底 PDF / GP5 导出
│   │   └── visualization/             # 诊断图生成
│   ├── data/
│   │   ├── di_clips/                  # 6 段真人 Telecaster 干声试听 (~4.3 MB)
│   │   ├── tone_bank/                 # 校准音色锚点 JSON (~45 KB)
│   │   └── models/
│   │       ├── style_model_v1.joblib  # 轻量 8 风格分类模型 (~5.7 MB)
│   │       └── style_model_v1.metrics.json
│   └── tests/                         # 安全审计与性能测试脚本
├── frontend/
│   ├── package.json
│   ├── src/                           # React + TypeScript 工作台源码
│   └── src-tauri/                     # Tauri 2 Rust 桌面壳源码与图标
└── docs/                              # 设计文档、安全与评测报告
```
