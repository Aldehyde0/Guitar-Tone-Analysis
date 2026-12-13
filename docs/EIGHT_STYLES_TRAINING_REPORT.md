# 八大主流电吉他风格：B 站采集、声学音色族学习与同步谱面汇总报告

> 刷新耗时：403.6s | 覆盖风格：**8 / 8 类全覆盖** | 核心展示曲目：**19 首**（学习语料共 **38 首真实 B 站分轨曲目**） | 检出同步六线谱：**16 / 19 首（共 369 页高清切片）**

## 1. 真实分轨声学音色族集成学习模型（Song-Grouped CV 严格无泄露验证）

- **训练样本总量**：`512` 个 10s 有效真实吉他分轨窗口（覆盖 `38` 首真实 B 站曲目，**严格不混入仿真评测集，零数据泄露**）
- **学习目标**：从八大主流风格曲目中提炼的 **5 大可物理观测声学音色族**（`clean` / `ambient_fx` / `crunch_rock` / `lead_solo` / `high_gain_metal`），避免同一首歌内“清音主歌 + 失真副歌”共用同一曲风标签导致的噪声污染
- **模型架构**：`RobustScaler + Soft-Voting Ensemble (ExtraTrees + MLP + LogisticRegression)`，融合进 [synthetic_bank.py](file:///f:/guitar/backend/app/tone_db/synthetic_bank.py) 作为高置信度贝叶斯先验（置信度阈值 `>= 0.45`）
- **窗口级 Out-of-Fold Top-1 / Top-2 准确率**：**82.2%** / **96.7%**（随机 5 类基线 `20.0%`）
- **窗口级 Macro-F1**：**43.6%**
- **真实歌曲级多数投票准确率（Leave-Song-Out）**：**92.1%**

### 各声学音色族 Out-of-Fold F1 表现

| 音色族 ID | 中文说明 | Out-of-Fold F1 |
| :--- | :--- | :---: |
| `clean` | 清音 / 抒情 / Funk / Neo-Soul | **56.9%** |
| `ambient_fx` | 氛围空间 / 合唱延迟清音 | **69.4%** |
| `crunch_rock` | 日摇轻过载 / 布鲁斯 / 英伦 Crunch | **91.5%** |
| `lead_solo` | 高把位歌唱感 Solo 主音 | **0.0%** |
| `high_gain_metal` | 现代高增益金属 / 音墙失真 | **0.0%** |

## 2. 八大主流风格已入库曲目与同步六线谱总表

| 风格 | 曲目标题 | 时长 | BPM / 调性 | 音色段数 | 同步六线谱页数 | 识别音色摘要 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 华语流行 / 抒情清音 | 20_21. 櫂 - ヨルシカ | 238s | 99 / Eb Major | 2 | **49 页** (conf 1.00) | S1:温暖爵士 / Ne / S2:日系轻过载 / 舒 |
| 日系摇滚 / 二次元摇滚 | BV1u14y1p7qz_希区柯克  Yorushika - Hitch | 246s | 85 / C# Major | 2 | **45 页** (conf 1.00) | S1:英伦经典摇滚 Cr / S2:日系摇滚 / 独立 |
| 日系摇滚 / 二次元摇滚 | BV1X24y1t7oQ_【TAB】[Alexandros]  閃光　白 | 261s | 103 / Ab Major | 2 | **45 页** (conf 0.90) | S1:美式清音 · 玻璃 / S2:英伦经典摇滚 Cr |
| 华语流行 / 抒情清音 | 01_01_BV1v43b6qEQ9_《晴天》 电吉他solo 谱子+伴 | 70s | 136 / G Major | 3 | **1 页** (conf 0.73) | S1:日系轻过载 / 舒 / S2:英伦经典摇滚 Cr / S3:日系轻过载 / 舒 |
| 华语流行 / 抒情清音 | 01_02_BV1AA41187Gu_【带谱】温柔（还你自由版）｜吉他S | 64s | 140 / G Major | 5 | **7 页** (conf 0.44) | S1:80s / 日摇合 / S2:日系摇滚 / 独立 / S3:日系轻过载 / 舒 / S4:日系摇滚 / 独立 |
| 日系摇滚 / 二次元摇滚 | 02_01_BV1YT411C7ik_【TAB譜】星座になれたら（若能化 | 272s | 123 / Ab Major | 6 | **36 页** (conf 0.87) | S1:Funk 紧凑强压 / S2:日系摇滚 / 独立 / S3:挖中频重金属失真（ / S4:日系摇滚 / 独立 |
| 日系摇滚 / 二次元摇滚 | 02_02_BV1JR4y1D7wy_Bocchi The Rock!  | 184s | 123 / Ab Major | 3 | **28 页** (conf 0.37) | S1:日系摇滚 / 独立 / S2:日系摇滚 / 独立 / S3:英伦经典摇滚 Cr |
| 经典摇滚 / 歌唱感 Solo | 03_01_BV1zP411S74e_Beyond乐队03版《海阔天空》 | 91s | 77 / E Major | 2 | **4 页** (conf 1.00) | S1:日系轻过载 / 舒 / S2:挖中频重金属失真（ |
| 经典摇滚 / 歌唱感 Solo | 03_02_BV1FE421T7Pf_Sweet Child o Min | 74s | 126 / C# Major | 3 | **14 页** (conf 0.37) | S1:英伦经典摇滚 Cr / S2:日系轻过载 / 舒 / S3:英伦经典摇滚 Cr |
| Funk / City Pop 律动 | 04_01_BV1At421a7ZY_「电吉他」Get Lucky ⧸M | 76s | 115 / F# Minor | 6 | **5 页** (conf 0.70) | S1:日系轻过载 / 舒 / S2:奶油琴颈高增益 S / S3:英伦经典摇滚 Cr / S4:日系轻过载 / 舒 |
| Funk / City Pop 律动 | 04_02_BV1S24y1y7u5_Funk 吉他solo 附带吉他谱 | 137s | 108 / C Minor | 2 | 无谱面 | S1:日系轻过载 / 舒 / S2:Funk 紧凑强压 |
| 布鲁斯 / Neo-Soul | 05_01_BV1SR4y1Z7Zi_John Mayer - Slow | 282s | 132 / C# Minor | 4 | **26 页** (conf 0.45) | S1:Funk 紧凑强压 / S2:80s / 日摇合 / S3:Funk 紧凑强压 / S4:日系摇滚 / 独立 |
| 布鲁斯 / Neo-Soul | 05_02_BV1nSLQ6REQ9_Life is Better-To | 284s | 157 / E Major | 6 | 无谱面 | S1:温暖爵士 / Ne / S2:奶油琴颈高增益 S / S3:温暖爵士 / Ne / S4:Funk 紧凑强压 |
| 经典英伦摇滚 / 流行朋克 | 06_01_BV1Zx4y1b7q4_Back In Black - A | 250s | 96 / E Major | 6 | **22 页** (conf 0.66) | S1:挖中频重金属失真（ / S2:英伦经典摇滚 Cr / S3:挖中频重金属失真（ / S4:英伦经典摇滚 Cr |
| 经典英伦摇滚 / 流行朋克 | 06_02_BV1ty411q7yi_Smells Like Teen  | 285s | 120 / F Minor | 10 | **34 页** (conf 0.65) | S1:挖中频重金属失真（ / S2:日系摇滚 / 独立 / S3:温暖爵士 / Ne / S4:挖中频重金属失真（ |
| 现代金属 / 硬摇滚 | 07_01_BV1JBrgBaEEE_动态谱 LINKIN PARK   | 185s | 110 / F# Minor | 7 | **16 页** (conf 0.82) | S1:日系轻过载 / 舒 / S2:现代紧实高增益（金 / S3:Funk 紧凑强压 / S4:现代紧实高增益（金 |
| 现代金属 / 硬摇滚 | 07_02_BV1p4411n7sd_【带谱教学】Metallica - | 154s | 106 / E Minor | 9 | 无谱面 | S1:现代紧实高增益（金 / S2:英伦经典摇滚 Cr / S3:现代紧实高增益（金 / S4:Funk 紧凑强压 |
| 氛围 / 后摇 / Shoegaze | 08_01_BV1w1wczbEGz_【电吉他TAB⧸盯鞋】ハイウェイ  | 246s | 129 / F# Major | 3 | **24 页** (conf 0.59) | S1:80s / 日摇合 / S2:日系摇滚 / 独立 / S3:80s / 日摇合 |
| 氛围 / 后摇 / Shoegaze | 08_02_BV1cckcYnExd_【扒谱】toe-《メトロノーム》( | 219s | 148 / E Minor | 2 | **13 页** (conf 0.84) | S1:温暖爵士 / Ne / S2:日系轻过载 / 舒 |
