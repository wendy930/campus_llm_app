# 数据核对报告（data_check）

- 数据目录: `C:\Users\wendy\Desktop\campus_llm_app综合实验代码包\campus_llm_app\data`
- 生成方式: `python scripts/check_data.py`（只读，不修改数据）
- 预期生成种子: 20260101

## 1. 规模与字段

| CSV | 行数 | 预期 | 字段 | 字段匹配 | 匹配 |
|---|---|---|---|---|---|
| `users.csv` | 320 | 320 | user_id, age, dept, device, group_id, signup_day | 是 | 是 |
| `items.csv` | 60 | 60 | item_id, title, category, owner_id, created_ts | 是 | 是 |
| `social.csv` | 971 | 971 | src, dst, weight | 是 | 是 |
| `interactions.csv` | 5290 | 5290 | user_id, item_id, ts, hour, device, action, dwell_sec, is_noise | 是 | 是 |
| `texts.csv` | 900 | 900 | text_id, text, label, label_source | 是 | 是 |
| `context.csv` | 5290 | 5290 | user_id, item_id, hour, device, is_weekend | 是 | 是 |

结论: 6 个 CSV 规模与字段全部匹配任务书。

## 2. 交互噪声 is_noise

- `is_noise=1`: **264 / 5290 = 4.99%**（预期约 5%）
- action=click: 200 / 3987 = 5.02%
- action=collect: 64 / 1303 = 4.91%

## 3. 文本标注一致性

标签分布 (label):

| label | 条数 |
|---|---|
| normal | 400 |
| ad | 190 |
| abuse | 170 |
| privacy | 140 |

标注来源 (label_source):

| label_source | 条数 | 占比 | 说明 |
|---|---|---|---|
| groupA | 824 | 91.56% | 与 label 一致 |
| groupB | 76 | 8.44% | 第二标注组噪声（与 label 不一致） |

- 一致率 (groupA): **824 / 900 = 91.56%**
- 不一致率 (groupB): **76 / 900 = 8.44%**（预期约 8% 噪声）

按 gen_data 模板反查文本真实类别：

- 未匹配模板: 0 / 900
- 文本实际类别 != label: **76 / 900 = 8.44%**
- groupA 不一致: 0 / 824
- groupB 不一致: 76 / 76

结论: `label_source=groupB` 对应第二标注组噪声，76/900 = 8.44% 即标注不一致率。

## 4. 附加检查

- context 与 interactions 逐行对齐 (user_id/item_id/hour/device): **5290 / 5290**
- `is_weekend=1`: 1333 / 5290 = 25.20%；`hour>=18` 行数: 1333
- 按 ts 计算的真实周末: 1481 / 5290 = 28.00%；`is_weekend` 与真实周末一致: 3180 / 5290
- 说明: `is_weekend` 实际编码为 `hour>=18`（是否晚间），字段名与语义不符。
- 交互覆盖用户: 319 / 320；无交互用户: u0320
- (user_id, item_id) 唯一对: 5290 / 5290
- social: 971 条边；自环 0；权重 0.300~0.999
- interactions ts 范围: 2026-03-01 00:00:00 ~ 2028-06-17 23:00:00

