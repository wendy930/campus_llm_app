# 数据说明书（Data Spec）

> 数据来源：`scripts/gen_data.py` 合成；随机种子固定为 **20260101**；禁止替换为公开数据集。  
> 复现命令：`python scripts/gen_data.py --out data --seed 20260101`

## 1. 数据集总览

| 数据集 | 文件 | 规模 | 字段 | 说明 | 随机种子 |
|---|---|---|---|---|---|
| D1 交互数据 | `interactions.csv` | 5290 条（320 用户 × 60 内容） | user_id, item_id, ts, hour, device, action, dwell_sec, is_noise | 隐式反馈（click/collect），含 5% 误点噪声标记 is_noise | 20260101 |
| D2 文本语料 | `texts.csv` | 900 条 | text_id, text, label, label_source | 四类群消息 normal/ad/abuse/privacy，含 8% 第二标注组噪声 | 20260101 |
| D3 社交关系 | `social.csv` | 971 条边 | src, dst, weight | 带权无向关系，无自环，权重 0.3–0.999 | 20260101 |
| D4 情境特征 | `context.csv` | 5290 条，与 D1 逐行对齐 | user_id, item_id, hour, device, is_weekend | 时段、设备、是否晚间；4 个字段与 D1 逐行一致 | 20260101 |
| 附：用户属性 | `users.csv` | 320 条 | user_id, age, dept, device, group_id, signup_day | 用户基础属性与分组 | 20260101 |
| 附：内容属性 | `items.csv` | 60 条 | item_id, title, category, owner_id, created_ts | 内容标题、类目、发布者 | 20260101 |

核对结论：6 个 CSV 的规模均与任务书一致；D1 与 D4 逐行校验通过（5290/5290）。


## 2. 字段字典

### users.csv（320 行）

| 字段 | 类型 | 说明 |
|---|---|---|
| user_id | string | 主键，`u0001`–`u0320` |
| age | int | 年龄，17–26 |
| dept | string | 院系：计算机学院 96、外国语学院 67、经管学院 74、艺术学院 83 |
| device | string | `android` / `ios` / `web` |
| group_id | int | 用户分组 0–3，每组 80 人；生成器用于偏好与社交概率 |
| signup_day | int | 注册天数，1–120 |

### items.csv（60 行）

| 字段 | 类型 | 说明 |
|---|---|---|
| item_id | string | 主键，`i0001`–`i0060` |
| title | string | `内容1`–`内容60` |
| category | string | 5 类循环：课程资料、社团活动、二手交易、失物招领、讲座信息 |
| owner_id | string | 发布者 user_id |
| created_ts | int | 0–20160（按 60×24×14 分钟生成，约 14 天） |

### interactions.csv（5290 行）

| 字段 | 类型 | 说明 |
|---|---|---|
| user_id | string | 用户 id |
| item_id | string | 内容 id；`(user_id, item_id)` 唯一，5290 行无重复 |
| ts | string | `YYYY-MM-DD HH:MM:SS`，实测 2026-03-01 00:00:00 至 2028-06-17 23:00:00 |
| hour | int | 0–23 |
| device | string | 取自用户属性，`android`/`ios`/`web` |
| action | string | `click` / `collect` |
| dwell_sec | int | 停留时长，5–300 秒 |
| is_noise | int | 0/1，误点噪声标记（5%） |

### texts.csv（900 行）

| 字段 | 类型 | 说明 |
|---|---|---|
| text_id | string | 主键，`t0001`–`t0900` |
| text | string | 共享话题 + 类别意图模板合成 |
| label | string | `normal` 400、`ad` 190、`abuse` 170、`privacy` 140 |
| label_source | string | `groupA` 824、`groupB` 76（8.44%） |

### social.csv（971 行）

| 字段 | 类型 | 说明 |
|---|---|---|
| src | string | 用户 id（边的一端） |
| dst | string | 用户 id（边的另一端） |
| weight | float | 关系强度，0.3–0.999 |

### context.csv（5290 行）

| 字段 | 类型 | 说明 |
|---|---|---|
| user_id | string | 与 interactions 同行一致 |
| item_id | string | 与 interactions 同行一致 |
| hour | int | 与 interactions 同行一致 |
| device | string | 与 interactions 同行一致 |
| is_weekend | int | 0/1；实际为 `hour >= 18`，语义是“是否晚间”（1333/5290 = 25.2%） |

> 注：`is_weekend` 的任务书说明为“是否晚间”，取值与说明一致，但字段名易误解为“是否周末”（按 ts 计算真实周末为 1481 行，占 28.0%），建议后续统一命名。


## 3. 噪声与双标注说明

### 3.1 交互误点噪声 `is_noise`

- 生成逻辑（`scripts/gen_data.py:87-88`）：先生成 5290 条交互，再随机抽取 `int(len(rows) * 0.05)` 条置 `is_noise=1`，结果可复现。
- 实测：264 / 5290 = **4.99%**，接近预期 5%。
- 分布：click 200/3987 = 5.02%，collect 64/1303 = 4.91%；android、ios、web 占比也接近 5%，没有明显偏置。
- 用途：用于误点识别或清洗评估。注意当前 `ml/data.py` 的 `build_matrix` 未过滤 `is_noise`，全部按正反馈置 1，后续可作为改进点。

### 3.2 文本第二标注噪声 `label_source`

- 生成逻辑（`scripts/gen_data.py:118-121`）：每条文本先按 `label` 选模板生成；以 8% 概率改为从其他三类模板生成文本，`label` 仍保留原类别，`label_source=groupB`。
- 实测：groupA 824 条，**groupB 76 条 = 8.44%**，符合 8% 预期。
- 一致性核对（按模板反查文本真实类别）：
  - 文本实际类别与 `label` 不一致：**76 / 900 = 8.44%**；
  - groupA：824 条全部一致（0 不一致）；
  - groupB：76 条全部不一致（100%）。
- 结论：`label_source=groupB` 直接对应第二标注组噪声，可作为“标注不一致”分析的口径；8.44% 即本数据集的标注噪声率。
