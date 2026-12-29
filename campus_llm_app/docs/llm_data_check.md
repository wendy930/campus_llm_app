# 文本数据与 LLM 审核接口核对记录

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
