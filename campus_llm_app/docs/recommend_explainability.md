# 推荐理由可核验性设计与验证说明

## 1. 原问题与目标

早期在线推荐接口的 `reason` 由“与你关注方向相近的《类别》内容”模板改写而来，同类内容得到相同理由，未引用用户真实历史交互或 ItemKNN 的具体贡献。界面虽然能显示该字符串，但不能算“可核验的推荐理由”。本次改造在不改变原推荐排序、不删除原字段的前提下，让每条推荐的理由与结构化证据均可回到真实交互矩阵、物品元数据与模型中间量逐项复核。

## 2. 证据的数学来源

`ml/recommend.py` 中 ItemKNN 使用余弦共现相似度并保留每个物品相似度最高的 `topk=30` 个邻居。定义 `S_eff` 为与 `ItemKNN.score(R)` 完全一致的 top-k 截断矩阵（保留拟合 dtype，避免 float32 舍入偏差），则：

```text
score(i, j) = (R @ S_eff)[i, j] = Σ_k R[i, k] × S_eff[k, j]
contribution(i, k, j) = R[i, k] × S_eff[k, j]
```

- `R[i,k]=1` 表示用户 i 与物品 k 有真实交互；候选 j 满足 `R[i,j]=0`。
- 对 `mock` 的 0/1 隐式反馈，某条历史交互的 contribution 数值等于其相似度；若未来 R 为加权反馈，该式仍成立。
- `ml/recommend_explainer.py::effective_similarity` 复现与打分相同的 top-k 截断，测试以 `R @ S_eff == ItemKNN.score(R)` 核对。
- `scripts/check_explainability.py` 独立重算每个来源物品的相似度、贡献、总分及计数，并检查文字中数值与来源标题一致。

## 3. 证据类型与生成规则

| `reason_evidence.type` | 触发条件 | 理由与证据行为 |
|---|---|---|
| `itemknn_contributions` | 有历史交互且至少一条历史物品对本候选有正相似度贡献 | `contributors` 给出贡献最高的最多 3 个真实历史物品的 `item_id / title / category / similarity / contribution / share`；同时给出历史数、正贡献邻居数、总分、top-3 合计占比、其余正贡献（按已展示的四位小数残差计）、方法与 `top_k` |
| `cold_start_exploration` | 用户历史交互数为 0 | `personalized=false`、`contributors=[]`、`total_score=0.0`；理由明确说明无法计算个性化相似度、本条按默认候选顺序作为探索，并给出可核验的全站交互数作为热度参考，不声称热度决定排序 |
| `no_positive_similarity_evidence` | 用户有历史交互，但本候选无正相似度贡献 | `personalized=false`、`contributors=[]`；理由诚实说明已有历史数但缺少个性化匹配依据，本条为补充探索候选 |

实现上，`build_reason_evidence_batch` 对一次请求的多个候选只拼接一次“历史物品 × 候选”贡献矩阵，再逐个构造明细；`build_reason_evidence` 是它的单候选封装。离线服务 `_warm` 一次批量预计算 UI 最大 `K=20` 范围内的静态证据，写入 `ENGINE["evidence_cache"]`；更大的 `k` 首次出现时按需补齐。解释缓存 `ENGINE["explain_cache"]` 保存 `{reason, reason_evidence}`，结果缓存仍保存最终 JSON bytes。

## 4. 接口契约（向后兼容）

`GET /api/recommend` 与 `POST /api/recommend_batch` 中每条对象保留原 `item_id / title / category / score / reason` 六个字段及类型，`reason` 仍为字符串；仅新增 `reason_evidence`。结构化证据字段以实际 API 返回为准，核心字段如下：

| 字段 | 类型 | 说明 |
|---|---|---|
| `type / method / top_k` | str / str / int | 证据类型、计算方法与 ItemKNN 截断邻居数 30 |
| `recommended_item` | object | `item_id / title / category` |
| `personalized` | bool | 是否存在个性化正贡献证据；冷启动及无正贡献为 false |
| `user_history_count` | int | 该用户交互过的不同物品数，等于 `R` 对应行非零数 |
| `positive_contributor_count` | int | 对该候选产生正贡献的历史物品数 |
| `total_score` | float | 与返回 `score` 一致的四位小数总分 |
| `item_interaction_count` | int | 该候选在全站的交互用户数，由 `R` 的列计数得到 |
| `contributors` | list[object] | 贡献最高的来源物品；每项含 item_id/title/category/similarity/contribution/share |
| `top_contributors_share` | float | 已列出的贡献最高来源合计占总分比例，四位小数 |
| `other_positive_contribution` | float | 其余正贡献的报告值，使已列贡献 + 该项 = total_score |

`u0020` 首条推荐的 `reason` 实际为：

> 为你推荐《内容42》：你曾交互的32条内容中，有28条对本推荐产生正贡献，合计贡献12.8098分。贡献靠前的是《内容7》（相似度0.6528，贡献0.6528）；《内容12》（相似度0.6488，贡献0.6488）；《内容17》（相似度0.6101，贡献0.6101）。

其 `reason_evidence` 中 `type=itemknn_contributions`、`user_history_count=32`、`positive_contributor_count=28`、`total_score=12.8098`、`top_contributors_share=0.1492`、`other_positive_contribution=10.8981`；三个来源物品为真实历史交互 `i0007/i0012/i0017`，各自的相似度、贡献、占比与原文可逐项核对。

## 5. 理由生成、后置校验与回退

- **离线 mock**：`LLMClient.explain(user_id, item_title, reason, evidence=...)` 直接调用确定性 `compose_reason`，不经过自由生成；同一证据得到同一正式理由。
- **真实大模型**：提示词只允许依据给定证据改写，要求保留推荐内容标题、每条来源标题、四位小数相似度/贡献/合计分与计数；模型返回先经 `validate_reason`，检查长度不超过 260 字符、非空、包含标题、历史数、正贡献数、总分、每个贡献来源标题及其相似度/贡献值。校验不通过或传输降级时自动回退确定性表述。
- **调用元数据**：`LLMClient.last_explain_meta` 记录 `grounded`、`model_output_accepted`、`used_fallback`、`degraded`、`validation`；旧的无 evidence 调用仅保留兼容，标记 `legacy_call_without_evidence`，线上推荐不使用。
- **界面**：`app/static/index.html` 默认演示用户改为有历史交互的 `u0020`。每张卡片先显示“推荐理由：{reason}”，再由 `reasonEvidenceHtml` 展示“可核验依据”：历史数、正贡献数、总分、top-3 占比及每个来源标题/相似度/贡献/占比。冷启动显示探索说明与全站热度参考，无正贡献显示诚实兜底。所有动态字段经 `esc()` 转义、数值经 `fmt()` 格式化。

## 6. 全量验证结果

复现命令（项目根目录）：

```bash
python -m unittest discover -s tests -v
python scripts/check_explainability.py
```

`reports/explainability_check.json` / `.md` 对真实推荐链路全部用户 Top-10 的检查结果：

| 指标 | 结果 |
|---|---:|
| 用户数 / 产生推荐用户数 | 320 / 310（10 名全交互用户无未读候选，空数组正确） |
| 检查推荐条目数 | 3079 |
| 个性化贡献证据 / 冷启动探索证据 / 无正贡献证据 | 3069 / 10 / 0 |
| `validate_reason` 证据锚点通过 | 3079/3079（100%） |
| 不同理由文本数 | 3079/3079 |
| 重算的贡献来源项数 | 9081 |
| 相似度/贡献/总分重算不一致数 | 0 |
| 伪造历史来源、标题或数值锚点缺失数 | 0 |
| top-3 贡献占总分比例：均值 / 最大值 | 41.94% / 100.00% |

`tests/test_recommend_explainer.py` 覆盖分数分解一致性、真实历史来源、冷启动与无正贡献探索、锚点校验、mock 直接生成、远端合法输出接受、远端幻觉输出回退、远端不可用降级以及在线接口每条推荐的证据契约；`tests/test_ui_contract.py` 覆盖界面对 `reason`、`reason_evidence` 的展示与转义。全部 37 项单元测试通过。

## 7. 结论与边界

- 对 3069 条有正贡献的推荐，每条理由均引用该用户真实历史内容的标题、余弦相似度、贡献分与总分，可到 `R`、`S_eff` 与原始物品表逐项复核；不同推荐的理由含不同目标标题与证据，不再共用固定模板。
- 理由只列贡献最高的 3 条来源，并非全部原因；其贡献占比均值 41.94%，报告同时提供其余正贡献及完整结构化明细，避免夸大单一来源。
- `u0320` 等无历史用户不编造个性化证据，明确说明默认顺序探索与热度参考；真正的个性化冷启动推荐仍属于可选改进方向，不在本次“使现有推荐理由可核验”的范围内。
- 离线指标均来自规则 `mock`；真实模型改写必须通过同一后置锚点校验，否则回退确定性证据表述。性能方面已重跑 `scripts/bench_recommend_p95.py` 并更新 `reports/perf_recommend.*`：缓存/批处理参考实现不一致数 0/320，提升冷请求与批量收益需要在启动时一次性预计算证据，相关首次开销与前后 P95 已如实记录。
