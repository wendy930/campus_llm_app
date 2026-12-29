# 文本数据与 LLM 审核接口核对记录

> 状态说明：本文保留第 3–5 天改造前的只读核对快照，用于追溯基线与问题来源。第 6–11 天改造完成后的最终行为、字段和指标已同步至 `docs/interface.md`、`docs/data_spec.md` 与 `reports/llm.md`。

## 1. 核对范围与依据

- 数据文件：`data/texts.csv`（D2 文本语料）。
- 数据生成：`scripts/gen_data.py`，固定随机种子 `20260101`。
- 审核接口：`ml/llm_client.py` 中的 `LLMClient.moderate(text)` 与 `extract_evidence(text, label)`。
- 评测入口：`ml/train.py` 中的 `run_llm`。
- 基线输出：`reports/llm.json`、`reports/llm.md`。
- 核对日期：2026-12-29；同步基线：`origin/main` 提交 `38fe762`。

## 2. texts.csv 字段核对

`data/texts.csv` 表头为 `text_id, text, label, label_source`，共 900 条记录，主键 `text_id` 无重复，`text` 字段无缺失或空值。字段与审核模块的对应关系如下。

| 字段 | 类型 | 数据含义 | 是否进入 `moderate(text)` | 说明 |
|---|---|---|---|---|
| `text_id` | string | 文本主键，覆盖 `t0001`–`t0900` | 否 | 仅用于数据定位与结果关联；`moderate` 不接收该字段，返回值中也不包含该字段 |
| `text` | string | 合成群消息原文 | 是，且为唯一业务入参 | 调用方将 `row["text"]` 原始字符串传入；审核证据也从该原文回溯 |
| `label` | string | 审核评价标签：`normal / ad / abuse / privacy` | 否 | 仅用于评测时与模型预测标签比较，不作为审核提示或输入特征；标签分布与第二标注组噪声说明见 `docs/data_spec.md` |
| `label_source` | string | 标注来源：`groupA / groupB` | 否 | 仅用于标注一致性与噪声分析；`moderate` 不读取该字段，当前 `run_llm` 也不按来源分层统计 |

字段核对结论：审核模块只需要 `text`；其余三个字段属于标识、评价或数据质量元数据，不会传入 `moderate`。因此调用方应按行读取 `text`，并在接口外部使用 `text_id` 关联预测结果。

## 3. 审核接口输入输出映射

`LLMClient.moderate(text)` 的输入为单条原始文本字符串，内部通过 `chat(messages)` 请求审核后端，再解析返回的 JSON。`mock` 后端离线执行时返回字段固定为以下三项：

| 返回字段 | 类型 | 含义 | 与 texts.csv 的关系 |
|---|---|---|---|
| `label` | string | 模型或规则给出的审核类别，取值 `normal / ad / abuse / privacy` | 评测时与数据行的 `label` 比较，计算 Accuracy 与 Macro-F1；两者含义不同，前者为预测值，后者为评价标签 |
| `confidence` | number | 审核置信度 | 数据文件无对应字段；`mock` 正常路径固定返回 `0.62`，JSON 解析失败路径为 `0.0` |
| `evidence` | string | 审核证据片段 | 由 `extract_evidence(text, predicted_label)` 从传入原文生成；不是 `texts.csv` 的现成列，也不使用数据行的 `label` 或 `label_source` |

`ml/train.py` 的 `run_llm` 取 `data["texts"][:200]`，逐条调用 `cli.moderate(t["text"])`，用 `t["label"]` 与预测结果的 `label` 计算指标。`text_id`、`label_source` 未传入模型；`confidence` 不参与 Accuracy 与 Macro-F1 计算。

## 4. 证据来源与回溯校验口径

### 4.1 证据片段来源

`moderate` 的返回流程如下：

1. 将 `text` 原文作为用户消息传给审核后端；`mock` 或远端模型会先生成包含 `label`、`confidence`、`evidence` 的 JSON 文本。
2. `moderate` 解析该 JSON 后，在返回前执行 `obj["evidence"] = extract_evidence(text, obj.get("label", "normal"))`，即**用本地抽取结果覆盖后端 JSON 中的原始 `evidence`**。
3. `extract_evidence` 的当前实现为：预测标签是 `normal` 时返回空字符串 `""`；预测标签是其他三类时返回 `text[:12]`，即输入原文的前 12 个字符。

因此，接口最终返回的 `evidence` 来源于本地函数 `extract_evidence`，其原料是传入的原文 `text` 和预测标签；既不是 `texts.csv` 的标注字段，也不是大模型最终输出的证据文本。

### 4.2 基线回溯校验口径

`run_llm` 对前 200 条样本逐条检查：

```python
if r["evidence"] and r["evidence"] in t["text"]
```

该口径同时要求两项：`evidence` 非空（真值判断），且 `evidence` 是原始 `text` 的子串。`normal` 预测的证据为空字符串，不计入通过数量，但分母仍包含全部 200 条样本。

基线 `reports/llm.json` 记录该项为 `evidence_in_text: "96/200"`，同时记录 `backend: "mock"`、`accuracy: 0.825`、`macro_f1: 0.8091`。本次复算前 200 条时，`mock` 预测为非 `normal` 的样本共 96 条，其 `evidence` 均等于对应原文的 `text[:12]` 且为非空子串；预测为 `normal` 的样本 `evidence` 均为空字符串，复算结果与基线报告一致。

该指标衡量的是“非空且在原文中逐字存在”，不直接衡量证据片段与触发标签的关键词重合度或语义充分性；相关数据与特征层风险另见本文后续核查记录。

## 5. LLM 侧数据与特征层待核查事项（只记录，暂不修改）

以下事项来自 `texts.csv`、`ml/llm_client.py`、`ml/train.py` 与 `app/main.py` 的只读核对；本阶段仅记录现象与影响，不修改业务代码，留待 LLM/前端功能实现阶段处理。

### 5.1 证据抽取规则与注释目标不一致

- `extract_evidence` 的文档说明要求抽取“命中关键词所在的连续片段”并尽量覆盖命中词，但实现没有定位触发词：非 `normal` 固定截取原文前缀 `text[:12]`，`normal` 固定返回空字符串。前缀虽然是原文的逐字子串，却可能与预测标签对应的触发词无关，甚至完全由中性话题词组成。
- `_mock` 内部其实使用 `EVIDENCE_PAT` 生成过候选片段，但 `moderate` 末尾无条件覆盖 `obj["evidence"]`，因此规则后端的候选证据、以及未来远端模型返回的证据，都不会成为最终输出。当前 `evidence` 实质上是按预测标签决定是否截取的固定前缀，而非审核依据抽取结果。
- 回溯指标只检查非空且为子串，因而无法区分“真正命中敏感信息或攻击性表达的片段”和“恰好是原文开头的中性文本”。同时 `normal` 的空证据不计通过，却仍占 `96/200` 的分母，指标口径需在后续改进时明确：`normal` 应如何证明无风险、非正常内容应如何衡量触发词覆盖率与证据精确性。

### 5.2 JSON 解析失败无重试，离线降级不完整

- `chat` 对真实后端仅发起一次请求，遇到 `URLError / TimeoutError / KeyError / ValueError` 等异常时直接返回 `_mock(messages)`，不存在重试次数、退避或超时重配；`mock` 本身为纯规则计算。
- `moderate` 对模型返回文本仅执行一次截取与 `json.loads`。解析失败时固定得到 `label="normal"`、`confidence=0.0`、`evidence=""`，没有第二次请求，也不会在解析失败后显式调用 `_mock` 做离线规则复核。
- 解析失败结果未区分于真实正常内容：`/api/publish` 当前只按 `label == "normal"` 决定 `published`，因此解析失败且置信度为 0.0 的返回在接口层仍会被视为通过并进入审核记录。该路径属于错误的静默降级，不能作为可靠的安全兜底。
- 返回对象没有 JSON Schema、枚举合法性、字段完整性、类型及置信度 `[0,1]` 范围校验；字段缺失或类型异常时，`moderate` 可能返回不完整结构或在后续操作中抛异常。

### 5.3 `explain` 为固定模板改写，且缺少后置校验

- `explain` 的系统提示要求生成一句不超过 40 字、不编造事实的中文解释，但返回值仅执行 `raw.strip().strip('"')`，没有长度、事实一致性、是否引用推荐依据等后置校验。
- `mock` 实际通过正则提取推荐依据，再套用固定句式 `因为你关注{reason}，所以为你推荐。`；应用传入的依据是固定的类别模板 `与你关注方向相近的《{category}》内容`。因此同类内容的推荐理由相同，既未使用用户的具体交互记录，也未引用物品相似度、邻居或其他数据证据。
- 当前线上推荐接口虽已将解释结果缓存并展示，但该理由不能视为“可逐条核验”的推荐解释；后续若把推荐解释纳入可解释性实验或报告，需要补充可验证的推荐依据与模板/模型输出校验，不能仅依赖提示词约束。

### 5.4 离线规则后端与模型元数据不一致

- `PROFILES` 未定义 `mock`，构造器回退到 `local` 默认值，因此默认实例表现为 `backend="mock"`，但 `model="Qwen2.5-7B-Instruct"`、`base_url="http://127.0.0.1:8000/v1"`、`api_key="EMPTY"`。`reports/llm.json` 与 `/api/stats` 同时显示 `backend="mock"` 和该模型名，容易被误读为真实调用了 Qwen。
- 该不一致不影响离线规则实际计算结果，但影响报告中的数据来源说明与实验归因。在正式报告中应明确基线是规则模拟；若后续接入真实后端，应记录实际 `LLM_BACKEND`、模型名、服务地址及输出日志，不应沿用默认元数据作为真实调用的证据。

### 5.5 文本标注噪声对 LLM 评价的影响尚未分层呈现

- `texts.csv` 中 `label_source=groupB` 的 76 条（8.44%）为第二标注组噪声，其 `label` 与生成模板所代表的文本实际类别不一致；`moderate` 不接收 `label_source`，模型无法区分标注来源。
- `run_llm` 直接以 `texts.csv` 的 `label` 作为评价目标，未按 `groupA / groupB` 分层输出结果。因此当前 Accuracy `0.825`、Macro-F1 `0.8091` 同时包含标注噪声影响，不能直接全部归因于审核规则或模型能力。后续实验应分别报告全量口径与无噪声子集口径，并说明噪声对指标的影响，但不得在未说明的情况下删除样本或美化结果。

## 6. 改造后状态对照

- 5.1 证据抽取已修复：不再使用固定 `text[:12]`，证据由本地函数从原文分句定位；`normal` 返回去除首尾空白的原文作为已审阅证据。统一口径下可回溯数由 `96/200` 提升至 `200/200`，详见 `reports/llm.md`。
- 5.2 结构化校验、重试与降级已实现：`moderate` 解析并校验 JSON，解析或校验失败按指数退避重试；耗尽后回退离线规则并返回 `degraded / degrade_reason / attempts`，不再把失败伪装成正常低置信度结果。真实后端传输失败同样重试后回退并标记 `backend_unavailable`。
- 5.3 后续可核验推荐理由改造已补充带 `evidence` 的正式路径：`mock` 由真实交互贡献确定性生成正式理由，真实模型输出必须通过标题/计数/相似度/贡献值锚点校验，失败回退；无 `evidence` 的旧固定模板仅保留兼容。最终设计与全量验证见 `docs/recommend_explainability.md`；上节历史快照描述的旧 `explain` 行为仍保留用于追溯。
- 5.4 默认 `mock` 的模型名元数据仍沿用 `local` 默认值；报告已明确标注实际后端为 `mock`，不将元数据显示当作真实模型调用证据。
- 5.5 本次未改动数据标签与原有 `mock` 分类规则，评测仍按全量 200 条统一口径；按标注来源分层评估仍可作为后续分析方向，本次未报告分层指标，也未通过删除样本来提高指标。
