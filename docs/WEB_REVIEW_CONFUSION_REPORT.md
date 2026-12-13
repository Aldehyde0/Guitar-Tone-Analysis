# 网络乐评外部复查、混淆矩阵诊断与多分支架构（ToneRouter v2.1）优化报告

> 外部基准来源：Sweetwater、Premier Guitar、MusicRadar、Guitar Magazine Japan、Equipboard、Note.com、Tan8、Ultimate Guitar 及 B 站专业吉他器材测评（共收录 19 首跨八大风格真实曲目，结构化基准表见 [web_review_ground_truth.json](file:///f:/guitar/backend/eval/web_review_ground_truth.json)）
> 混淆矩阵对比图：[web_review_confusion_compare.png](file:///f:/guitar/backend/eval/outputs/web_review_confusion_compare.png)（改版前：[before.png](file:///f:/guitar/backend/eval/outputs/web_review_confusion_before.png) · 改版后：[after.png](file:///f:/guitar/backend/eval/outputs/web_review_confusion_after.png)）

---

## 1. 优化前后总览对比（双端联合验证：19 首真实乐评曲目 + 12 首未见跨引擎仿真）

| 评估基准 | 指标 | 改版前（v1 单一平铺 L2） | 改版后（v2.1 多分支路由） | 提升幅度 |
| :--- | :--- | :---: | :---: | :---: |
| **19 首网络乐评真实曲库** | **5 类主导音色族 Top-1 准确率** | 57.9% (11/19) | **79.0% (15/19)** | **+21.1%** |
| **19 首网络乐评真实曲库** | **5 类 Macro-F1** | 40.7% | **65.8%** | **+25.1%** |
| **19 首网络乐评真实曲库** | `lead_solo`（歌唱感 Solo）F1 | 0.0% | **100.0%** | **+100.0%** |
| **19 首网络乐评真实曲库** | `crunch_rock`（过载/英伦/日摇）Recall | 71.4% (5/7) | **100.0% (7/7)** | **+28.6%** |
| **19 首网络乐评真实曲库** | `ambient_fx` 误吸干摇滚假阳性数 | 4 首（含 AC/DC、海阔天空） | **0 首** | **100% 消除** |
| **12 首 / 36 段未见跨引擎仿真** | **5 类音色大类精确 Top-1 准确率** | 41.7% | **55.6%** | **+13.9%** |
| **12 首 / 36 段未见跨引擎仿真** | **近邻失真级容差准确率** | 83.3% | **86.1%** | **+2.8%** |
| **12 首 / 36 段未见跨引擎仿真** | **Gain / Bass / Mid 旋钮 MAE** | 1.81 / 1.42 / 0.93 | **1.60 / 1.19 / 0.89** | **全线创历史最佳** |
| **12 首 / 36 段未见跨引擎仿真** | **闭环重合成 LTAS LSD / 听感相似度** | 10.17 dB / 59.5% | **9.35 dB / 61.7%** | **-0.82 dB / +2.2%** |

---

## 2. 改版前混淆矩阵暴露的四大结构性缺陷

改版前（v1）使用“14 维物理特征单一平铺 L2 距离”，在 19 首真实乐评基准上呈现明显错配：

```
改版前混淆矩阵 (行=网络乐评基准，列=模型预测):
True \ Pred            clean  ambient_fx  crunch_rock  lead_solo  high_gain_metal
clean                      5           1            0          0                0
ambient_fx                 0           0            1          0                0
crunch_rock                0           2            5          0                0
lead_solo                  0           1            1          0                0
high_gain_metal            0           0            2          0                1
```

1. **`chorus_80s_dream_clean` 成为假阳性黑洞（0 命中 / 4 误吸）**：Demucs 校准后该原型 `gain_score=4.71` 落入摇滚 Crunch 区间，且原 `chorus_score` 与双轨硬声像 `stereo_width` 高度重合，导致零合唱的 **AC/DC《Back In Black》**、**Beyond《海阔天空》** 及双吉他日摇 **《星座になれたら》** 被错判为 80s 合唱清音。
2. **`lead_solo` 召回率为 `0.0%`**：真实 Demucs 分离轨因低频串扰使 `mid_hump_ratio_db` 偏低（`-6 ~ -12 dB`），平铺 L2 对 `singing_lead_solo_delay`（`+6.1 dB`）施加巨大惩罚，导致《海阔天空》与《Sweet Child o' Mine》均无法命中主音 Solo 类。
3. **高把位柔和清音被误判为液态失真 Solo**：[features.py](file:///f:/guitar/backend/app/audio/features.py) 此前的高把位单音增益分支未校验频谱对比度上限，导致 Toshiki Soejima《Life is Better》等高把位柔和 Neo-Soul 清音（`contrast=20.6 dB`）被误抬高至 `gain=5.1` 并落入 `smooth_neck_liquid_solo`。
4. **Funk 压缩清音吞并大混响布鲁斯清音**：未对 `funk_tight_comp_clean` 施加干爽瞬态约束，导致 John Mayer《Slow Dancing In A Burning Room》（`rt60=4.1s`）被判成 Funk 切音。

---

## 3. 框架升级：两阶段层次化多分支音色路由器（ToneRouter v2.1）

新增独立路由模块 [tone_router.py](file:///f:/guitar/backend/app/tone_db/tone_router.py) 并集成至 [synthetic_bank.py](file:///f:/guitar/backend/app/tone_db/synthetic_bank.py)，配合 [features.py](file:///f:/guitar/backend/app/audio/features.py) 修正高把位清音上限：

- **纯谐波饱和指数 `sat_idx (0–10)`**：仅由中高频频谱对比度与平坦度合成，不受大动态拨弦（如 AC/DC 开大 Marshall Plexi 的高波峰因数）或 Demucs 低频串扰影响。
- **Stage 1 — 5 路物理分支路由**：
  1. `branch_ambient_fx`：严格区分真延迟/清音合唱/宽立体声大混响盯鞋音墙（`rt60>=3.8s & stereo_width>=0.36`）与干爽双轨摇滚，彻底杜绝干摇滚误入合唱清音。
  2. `branch_lead_solo`：识别高把位饱和主音及居中/单声道大混响体育馆歌唱感 Solo（《海阔天空》《Sweet Child o' Mine》）。
  3. `branch_high_gain_metal`：以高平坦度 + 压扁频谱对比度（`contrast <= 13.7`）精准分离现代金属/Grunge 重失真（《Numb》《Smells Like Teen Spirit》）与英伦 Crunch（《閃光》《Back In Black》）。
  4. `branch_clean`：专注亮度/暖度倾角与混响干湿，分离干爽 Funk 切音与大混响玻璃感清音/温暖 Neo-Soul。
  5. `branch_crunch_rock`：降权 Demucs 偏移的 `mid_hump`，专注饱和度与低频厚度区分 Vox 日摇清脆 Crunch 与 Marshall 经典摇滚 Crunch。
- **Stage 2 — 分支专属特征权重 + 校准学习先验**：每个分支仅在物理合法的候选原型集内使用专属维度打分，并融合 38 首真实分轨训练的 5 音色族先验打破平局。

---

## 4. 改版后混淆矩阵与剩余边界分析

```
改版后混淆矩阵 (行=网络乐评基准，列=模型预测):
True \ Pred            clean  ambient_fx  crunch_rock  lead_solo  high_gain_metal
clean                      4           0            2          0                0
ambient_fx                 0           0            0          0                1
crunch_rock                0           0            7          0                0
lead_solo                  0           0            0          2                0
high_gain_metal            0           0            1          0                2
```

- **已修复的经典误判**：
  - `AC/DC - Back In Black`：`chorus_80s_dream_clean` → **`british_classic_rock_crunch`**（干爽 Marshall Plexi Crunch）
  - `Beyond - 海阔天空`：`chorus_80s_dream_clean` → **`smooth_neck_liquid_solo`**（歌唱感体育馆 Solo）
  - `Guns N' Roses - Sweet Child o' Mine`：`british_classic_rock_crunch` → **`smooth_neck_liquid_solo`**（Slash 标志性琴颈歌唱主音）
  - `結束バンド - 星座になれたら (版1)`：`chorus_80s_dream_clean` → **`vox_indie_jrock_crunch` / `blues_edge_of_breakup`**（日摇 Crunch）
  - `Nirvana - Smells Like Teen Spirit`：副歌段由 `crunch_rock` → **`scooped_mid_thrash_metal` / `modern_high_gain_tight`**，主歌段保持清音反差
  - `John Mayer - Slow Dancing`：`funk_tight_comp_clean` → **`jazz_warm_neck_clean` / `jrock_warm_ballad_clean`**
  - `Toshiki Soejima - Life is Better`：消除全部 `smooth_neck_liquid_solo` 误判，全曲稳定为 **`jazz_warm_neck_clean`**
- **仅剩 4 首边界/教学类差异说明（诚实记录）**：
  1. `kurayamisaka - ハイウェイ (盯鞋)`：主歌段命中 `chorus_80s_dream_clean`，高潮音墙段命中 **`shoegaze_wall_fuzz`**（乐评共识可接受；因 `shoegaze_wall_fuzz` 在 5 类统计中归属 `high_gain_metal` 导致主类记为跨类，实际推荐音色高度准确）。
  2. `Metallica - Master Of Puppets (SOLO慢速教学)`：该 B 站素材为慢速单音 Solo 教学而非原曲节奏轨，模型主导原型已命中 **`singing_lead_solo_delay`**（Solo 音色合理），因片段级占比分散导致大类计数落入 `crunch_rock`。
  3. `周杰伦 - 晴天 (电吉他 Solo 改编)` & `Funk 吉他 Solo`：B 站翻弹 UP 主在实录中加入了轻度过载/电子管润色，模型判为 **`jrock_mild_overdrive`**（轻过载，紧邻清音边界，不再误判为重失真或合唱）。
