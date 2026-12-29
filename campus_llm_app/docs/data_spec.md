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


## 4. 特征工程说明

### 4.1 交互矩阵 R

- `build_matrix(inter, n_users=320, n_items=60)`：按 `u0001→0`、`i0001→0` 映射，返回 `float32` 矩阵 `R`，形状 `320 × 60`。
- 取值：只要存在一条交互记录即置 `1.0`；`click`/`collect` 均视为正反馈，未使用 `is_noise`、`dwell_sec`、`action` 加权。
- 实测：5290 个 1（无重复 user-item 对），密度 5290/19200 ≈ 27.55%；`u0320` 没有交互（全零行）。
- 切分：`train_test_split(rows, test_ratio=0.2, seed=42)` 按行随机切分，得到 4232 条训练、1058 条测试。

### 4.2 文本矩阵 X

- `build_text_matrix(texts)`：字符级词袋；词表取全部文本出现过的字符并排序，实测 **153 个字符**。
- 矩阵 `X` 形状 `900 × 153`，`float32`；实现为字符出现次数累加（`X[i, c] += 1`），不是注释所写的“二元特征”，即“词袋 + 二元特征”的注释与实际计数实现不一致。
- 标签 `y`：`labels = sorted(...)` = `['abuse', 'ad', 'normal', 'privacy']`，对应 0/1/2/3。

### 4.3 社交边

- `social_edges(social, n_users=320)` → `[(src_idx, dst_idx, weight), ...]`，共 971 条。
- 原始边按无向关系存储一次；SocialMF 中构建对称邻接矩阵 `W[a,b]=W[b,a]=weight`，无自环，权重范围 0.3–0.999。

### 4.4 用户分组

- `group_users_by_dept(users)` → `{dept: [user_id, ...]}`：计算机学院 96、外国语学院 67、经管学院 74、艺术学院 83。
- `users.group_id` 为 0–3，每组 80 人；生成器按组设置内容偏好（0：课程资料/讲座信息；1：社团活动/讲座信息；2：二手交易/失物招领；3：失物招领/二手交易），社交生成概率为同组 0.06、异组 0.006。
- 用户相似度补充：`jaccard_matrix(R)` 返回 `320 × 320` 用户 Jaccard 相似度（`|u∩v| / |u∪v|`，对角线为 0）。

### 4.5 当前未进入模型的特征

- `context.csv` 的时段、设备、是否晚间，以及 D1 的 `action`、`dwell_sec`，目前未被 `build_matrix` / 各模型使用，可作为后续特征工程扩展方向。


## 5. LLM 审核模块的数据依赖（LLM/前端侧补充）

> 本节说明 D2 文本语料与 `ml/llm_client.py` 的数据对接关系，并已按第 6–11 天改造后的实现更新。改造前核对快照见 `docs/llm_data_check.md`，最终接口字段见 `docs/interface.md` 第 4 节。

### 5.1 输入字段与评价字段

| `texts.csv` 字段 | 是否传入审核模块 | 在 LLM 审核链路中的作用 |
|---|---|---|
| `text` | 是，唯一业务入参 | 以原始字符串传入 `LLMClient.moderate(text)`；也是审核证据的唯一原文来源 |
| `label` | 否 | 仅用于 `ml/train.py` 的 `run_llm` 与预测标签比较并计算 Accuracy、Macro-F1；不进入提示词，不作为特征 |
| `label_source` | 否 | 标注组来源，仅用于数据质量分析；审核模块不读取该字段，当前 LLM 报告未按 `groupA/groupB` 分层 |
| `text_id` | 否 | 仅用于样本标识与结果关联；`moderate` 的返回值不含该字段，需由调用方在外部关联 |

- `moderate` 的业务字段为 `label / confidence / evidence`，分别对应预测类别、置信度与可回溯证据片段；另返回 `degraded / degrade_reason / attempts` 说明是否降级、降级原因和上游尝试次数。评测指标只使用 `label`；`evidence` 另用于回溯率统计，`confidence` 与降级元数据不参与 Accuracy、Macro-F1 计算。
- 评测取 `texts.csv` 的前 200 行（生成脚本已使用固定种子打乱行顺序）。`moderate` 对输入只进行模型判定，不读取该行的 `label` 或 `label_source`；`groupB` 标签噪声会保留在评价标签中。
- `LLMClient.explain(user_id, item_title, reason, evidence=None)` 不直接读取 `texts.csv`。带结构化 `evidence` 的线上路径完全依赖推荐数据：交互矩阵 `R`、物品表标题/类目、ItemKNN top-k 相似度及真实贡献分；离线 `mock` 使用确定性证据表述，真实模型的改写须通过标题、计数、相似度与贡献值锚点校验，否则回退。它仍返回字符串，并复用 `chat` 的传输重试/离线回退；`last_explain_meta` 记录接受/回退/降级状态。详见 `docs/recommend_explainability.md`。

### 5.2 证据片段的来源

1. 审核后端先返回包含 `label / confidence / evidence` 的 JSON 文本；`moderate` 依次进行 JSON 解析、字段/类型/枚举/范围校验，并在返回前统一执行 `obj["evidence"] = extract_evidence(text, 预测label)`，覆盖后端给出的候选证据字段。
2. 最终返回的 `evidence` 来自本地 `extract_evidence`，始终是输入原文的连续子串：预测为 `normal` 时返回去除首尾空白的原文本身作为已审阅证据；预测为 `ad / abuse / privacy` 时优先返回包含该类别线索词的原文分句，未识别到线索时回退为去除首尾空白的整段原文。它不读取数据行的 `label` 或 `label_source`，也不是数据文件中的既有字段，且不再固定截取 `text[:12]`。
3. `ml/train.py` 的回溯口径保持为 `r["evidence"] and r["evidence"] in t["text"]`：证据须非空且为对应原文的连续子串，分母固定为前 200 条。改造前基线为 `96/200`（48%）；改造后 `normal` 亦有非空原文证据，`reports/llm.json` 与 `reports/llm.md` 记录为 `200/200`（100%），Accuracy `0.8250`、Macro-F1 `0.8091` 与基线持平，规则 `mock` 的降级次数为 0。

### 5.3 后端切换环境变量

`LLMClient()` 在 `ml/train.py` 的 `run_llm` 与 `app/main.py` 中均以无参方式构造，因此运行进程的环境变量决定审核后端；显式构造参数优先于环境变量，其次取内置后端配置。

| 环境变量 | 作用 | 默认值或可选值 |
|---|---|---|
| `LLM_BACKEND` | 选择后端，不区分大小写 | 未设置时为 `mock`（离线规则模拟）；可选 `dashscope / deepseek / zhipu / local / ollama` |
| `LLM_BASE_URL` | 覆盖 OpenAI 兼容服务地址 | 未设置时取对应后端内置地址；`local` 默认 `http://127.0.0.1:8000/v1`，`ollama` 默认 `http://127.0.0.1:11434/v1` |
| `LLM_MODEL` | 覆盖模型名 | 未设置时取对应后端默认模型；如 `deepseek-chat`、`glm-4-9b-chat`、`qwen2.5:7b`、`Qwen2.5-7B-Instruct` |
| `LLM_API_KEY` | 远端 OpenAI 兼容接口的 Bearer 凭据 | 未设置时为 `EMPTY`；`mock` 不使用该凭据，真实云端后端需按平台填写 |

当前默认运行 `LLM_BACKEND=mock` 时不发起网络请求，`LLM_BASE_URL`、`LLM_MODEL` 不影响规则执行；但由于 `PROFILES` 未单独登记 `mock`，实例的 `.model` 与 `.base_url` 元数据会回退为 `local` 的默认值（`Qwen2.5-7B-Instruct`、`http://127.0.0.1:8000/v1`）。因此报告中的 `model` 名称不代表离线规则实际调用了该模型；后端切换与各后端内置地址详见 `docs/interface.md` 第 4.1 节。

重试与降级配置通过构造参数 `max_retries`、`backoff_base` 设置，`train.py` 与 `app/main.py` 的无参构造采用默认值：`max_retries=2`（首次请求后最多重试 2 次）、`backoff_base=0.1` 秒（指数退避等待 0.1、0.2 秒）。真实后端传输异常或模型输出不合法时按该预算重试，仍失败则改用离线规则结果并标记 `degraded=true`；纯 `mock` 运行属于正常离线配置，不标记降级。
