# ToneCraft-Sim 跨引擎闭环仿真验证报告

> 生成时间耗时：49.6s | 样本规模：**12 首多段落混音 MP3（共 36 个独立音色段落）**
> 仿真物理资产：真实 Fender Telecaster 干琴 DI (`1`)、真实硬件 Ibanez TS9 采样 (`1`)、真实箱体 IR 卷积 (`4` 个 `.wav`)

## 1. 四维核心量化成绩单（ToneCraft vs 随机基线）

| 评估维度 | 指标 | ToneCraft 实测 | 随机基线 | 结论 |
| :--- | :--- | :---: | :---: | :--- |
| **分段边界** | Boundary F1 (`±2.0s`) | **67.2%** | — | 跨引擎真实混音下音色切换切点表现 |
| **音色大类** | 5 类 Top-1 准确率 / 邻近失真级容差 | **55.6%** / **86.1%** | 20.0% | 显著优于随机基线 |
| **旋钮 MAE (0–10)** | Gain / Bass / Mid / Treble | **1.6 / 1.19 / 0.89 / 1.72** | 2.63 / 1.06 / 1.37 / 1.06 | 越低越精准 |
| **闭环重合成声学距离** | LTAS Log-Mel LSD (dB) | **9.35 dB** | 11.69 dB | 相同 DI 按推荐旋钮重建的频谱贴合度 |
| **闭环重合成多分辨损失** | MR-STFT Loss | **2.461** | 2.694 | 时频纹理还原度 |
| **闭环动态还原** | Crest Factor 误差 (dB) | **1.00 dB** | 1.23 dB | 压缩与削波动态还原精度 |
| **综合闭环听感相似度** | Perceptual Similarity | **61.7%** | 57.9% | 克服参数多解性的端到端声学得分 |

## 2. 五大效果器开关检测 F1

| 效果器模块 | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| 压缩 (Compressor) | 57.1% | 66.7% | **61.5%** |
| 前级推子 (Boost/TS) | 53.3% | 57.1% | **55.2%** |
| 节拍延迟 (Delay) | 0.0% | 0.0% | **0.0%** |
| 空间混响 (Reverb) | 64.7% | 95.7% | **77.2%** |

## 3. 逐曲仿真明细

| Track | 真实/预测 BPM | 分段 F1 | 预测段数 | 真实→预测大类映射 |
| :--- | :---: | :---: | :---: | :--- |
| `sim_01` | 132 / 132.5 | 67% | 2 | high_gain_metal->high_gain_metal, clean->high_gain_metal, clean->clean |
| `sim_02` | 124 / 123.0 | 67% | 2 | crunch_rock->crunch_rock, crunch_rock->crunch_rock, high_gain_metal->high_gain_metal |
| `sim_03` | 132 / 132.5 | 50% | 3 | clean->crunch_rock, high_gain_metal->high_gain_metal, lead_solo->high_gain_metal |
| `sim_04` | 124 / 123.0 | 100% | 3 | crunch_rock->high_gain_metal, ambient_fx->ambient_fx, crunch_rock->crunch_rock |
| `sim_05` | 132 / 132.5 | 100% | 3 | high_gain_metal->high_gain_metal, crunch_rock->crunch_rock, ambient_fx->ambient_fx |
| `sim_06` | 132 / 132.5 | 40% | 4 | clean->clean, ambient_fx->ambient_fx, crunch_rock->lead_solo |
| `sim_07` | 118 / 117.5 | 50% | 3 | lead_solo->crunch_rock, clean->clean, high_gain_metal->crunch_rock |
| `sim_08` | 118 / 117.5 | 67% | 2 | clean->crunch_rock, crunch_rock->lead_solo, clean->lead_solo |
| `sim_09` | 132 / 132.5 | 0% | 2 | high_gain_metal->high_gain_metal, crunch_rock->crunch_rock, lead_solo->crunch_rock |
| `sim_10` | 118 / 117.5 | 67% | 2 | crunch_rock->crunch_rock, crunch_rock->crunch_rock, high_gain_metal->crunch_rock |
| `sim_11` | 105 / 105.5 | 100% | 3 | lead_solo->crunch_rock, ambient_fx->ambient_fx, high_gain_metal->clean |
| `sim_12` | 105 / 105.5 | 100% | 3 | lead_solo->crunch_rock, clean->clean, crunch_rock->lead_solo |
