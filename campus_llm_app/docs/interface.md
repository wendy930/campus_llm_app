# 模块图与接口文档

## 1. 模块图

```mermaid
flowchart TB
  subgraph OFF["离线实验链路"]
    GEN["scripts/gen_data.py"] --> DATA[("data/*.csv")]
    DATA --> LOAD["ml/data.py<br/>加载 / 矩阵 / 切分"]
    LOAD --> TRAIN["ml/train.py"]
    TRAIN --> SV["ml/supervised.py"]
    TRAIN --> CL["ml/cluster.py"]
    TRAIN --> REC["ml/recommend.py"]
    TRAIN --> LLM["ml/llm_client.py"]
    SV --> REP[("reports/<br/>supervised · cluster · recommend · llm")]
    CL --> REP
    REC --> REP
    LLM --> REP
  end

  subgraph ON["在线服务链路"]
    UI["app/static/index.html"] <-->|"GET / POST /api/*"| API["app/main.py<br/>FastAPI :8000"]
    API --> LOAD2["ml/data.py"]
    API --> REC2["ml/recommend.py<br/>ItemKNN"]
    API --> LLM2["ml/llm_client.py<br/>moderate / explain"]
  end
```
## 2. 分工与文件所有权

| 成员 | 角色 | 负责模块 | 负责文件 | 对应必做项 |
|---|---|---|---|---|
| wendy930 | ML/推荐侧 | 数据加载、分类、聚类、推荐、离线实验、性能优化 | `ml/data.py`、`ml/supervised.py`、`ml/cluster.py`、`ml/recommend.py`、`ml/train.py`（推荐实验部分）、`scripts/gen_data.py`、`scripts/check_data.py`、`scripts/exp_*.py`、`scripts/bench_recommend_p95.py`、`reports/supervised.*`、`reports/cluster.*`、`reports/recommend.*`、`reports/data_check.md`、`reports/exp_*`、`reports/perf_recommend.*` | 数据与特征工程、超参数实验、SocialMF/冷启动复现与改进、推荐缓存与批处理、P95 优化 |
| zzzztttxxr | LLM/前端侧 | 大模型审核与解释、Web 接口、前端展示、LLM 侧数据核对与验证 | `ml/llm_client.py`、`ml/train.py`（仅 `run_llm` 与报告输出）、`app/main.py`（仅核对，LLM/展示相关部分）、`app/static/index.html`、`tests/test_llm_moderation.py`、`tests/test_ui_contract.py`、`reports/llm.*`、`docs/interface.md`、`docs/data_spec.md`（LLM 数据依赖部分）、`docs/llm_data_check.md`、`docs/llm_baseline_review.md`、`docs/recommend_filter_impact.md` | 审核结构化 JSON、字段校验、重试与离线降级、证据回溯修复、LLM 数据依赖核对、改造前后指标对比、推荐理由与审核证据的界面展示 |

### 公共文件
- `requirements.txt`
- `app/main.py`
- `ml/data.py`
- `scripts/gen_data.py`
- `docs/interface.md`
- `README.md`

### 协作约定
- 主分支 `main` 保持可运行；各自在功能分支开发（`feat/ml-tuning`、`feat/llm-explain`）。
- 各自分支改完通过 PR 合并到 `main`，提交信息写清改动。
- 公共文件避免同时修改，先改的人推完，另一人 pull 后再改。

## 3、 ML 侧接口文档（交界）

> 仅保留 ML 侧与 LLM / 前端侧的接口约定，内部函数从略。（ctrl+shift+V展示渲染后表格）

## ML 侧提供给后端 / LLM 侧的接口

| 调用方 | 接口 | 入参 | 返回 / 字段 |
|---|---|---|---|
|`app/main.py` | `data.load_all(data_dir)` | 数据目录 | dict：`users, items, social, inter, texts, context` |
| `app/main.py` | `data.build_matrix(inter, n_users, n_items)` | 交互列表、用户数、内容数 | `R (n_users, n_items)` 0/1 矩阵 |
| `app/main.py` | `data.social_edges(social, n_users)` | 社交列表、用户数 | `[(uid_a, uid_b, weight), ...]` |
| `app/main.py` | `recommend.ItemKNN(topk=30).fit(R)` | 交互矩阵 | 模型对象 |
| `app/main.py` | `recommend.ItemKNN.score(R)` | 交互矩阵 | `S (n_users, n_items)` 评分矩阵 |
| `app/main.py` / ML 报告 | `llm_client.LLMClient()` | 环境变量 `LLM_BACKEND / LLM_BASE_URL / LLM_MODEL / LLM_API_KEY` | 对象，含 `.backend`、`.model` |
| `app/main.py` / ML 报告 | `LLMClient.moderate(text)` | 待审核文本 | `{label, confidence, evidence}`，`label ∈ normal/ad/abuse/privacy` |
| `app/main.py` | `LLMClient.explain(user_id, item_title, reason)` | 用户、标题、依据 | 推荐理由字符串 |

## 后端 / 前端侧字段约定

| 路由 | 入参 | 返回字段 |
|---|---|---|
| `POST /api/publish` | `{text}` | `{audit: {label, confidence, evidence}, published: bool}` |
| `GET /api/recommend` | `user_id, k` | `[{item_id, title, category, score, reason}]` |
| `GET /api/audit` | `limit` | `[{text, label, confidence, evidence}, ...]` |
| `GET /api/stats` | 无 | `{users, items, interactions, llm_backend, llm_model, warm_sec, cache_size}` |

<a id="llm-interface"></a>
## 4. LLM 审核与解释接口（LLM/前端侧补充）

本节由 zzzztttxxr 根据 `ml/llm_client.py` 改造后的实际实现补充。改造前基线与疑点另见 `docs/llm_baseline_review.md`、`docs/llm_data_check.md`；本节描述当前稳定接口。

### 4.1 客户端构造与后端选择

```python
LLMClient(backend=None, base_url=None, model=None, api_key=None,
          max_retries=None, backoff_base=None)
```

参数解析优先级为：显式入参、环境变量 `LLM_BACKEND / LLM_BASE_URL / LLM_MODEL / LLM_API_KEY`、对应后端默认值。`backend` 会转换为小写，`base_url` 会移除末尾的 `/`。实例属性包括 `.backend`、`.model`、`.base_url`、`.api_key`、`.calls`、`.max_retries`、`.backoff_base`、`.last_chat_meta`、`.last_error`。`max_retries` 默认 2（首次请求后最多再重试 2 次），`backoff_base` 默认 0.1 秒（第 1、2 次重试前分别等待 0.1、0.2 秒，指数退避）；显式传入负数或非有限退避基数会抛出 `ValueError`。

| `LLM_BACKEND` | 代码内置默认 `base_url` | 代码内置默认 `model` | 说明 |
|---|---|---|---|
| `mock`（未设置时的默认） | 未在 `PROFILES` 中单独登记，实际回退到 `local` 的默认值 | `Qwen2.5-7B-Instruct` | 离线规则模拟实现，不发起网络请求 |
| `dashscope` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen2.5-7b-instruct` | 百炼 OpenAI 兼容接口 |
| `deepseek` | `https://api.deepseek.com/v1` | `deepseek-chat` | DeepSeek API |
| `zhipu` | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-9b-chat` | 智谱开放平台 |
| `local` | `http://127.0.0.1:8000/v1` | `Qwen2.5-7B-Instruct` | 本地 vLLM 等 OpenAI 兼容服务 |
| `ollama` | `http://127.0.0.1:11434/v1` | `qwen2.5:7b` | 本地 Ollama；模块顶部注释未列出，但 `PROFILES` 已包含该配置 |

### 4.2 文本审核接口 LLMClient.moderate(text)

**接口说明**：对单条文本执行审核，并返回结构化的审核结果字典。

**入参**

- 名称：text。
- 类型：str。
- 含义：待审核的原始文本。

**返回值**

返回 Python 字典（dict）。业务字段固定为 label、confidence、evidence 三项，另附 degraded、degrade_reason、attempts 三项降级与尝试元数据；接口约定不更名、不嵌套。

| 字段 | 类型 | 接口约定 | 当前实现 |
|---|---|---|---|
| label | str | 四分类标签之一：normal、ad、abuse、privacy | 必须是上述枚举字符串；类型或取值不合法触发重试/降级。mock 使用内置关键词规则按 ad、abuse、privacy 的先后顺序匹配，均未命中返回 normal；规则本身未改动，以保持与基线指标可比 |
| confidence | float | 置信度，有限数值且满足 0.0 ≤ confidence ≤ 1.0 | 布尔值、字符串、NaN、Infinity、越界值均判为 schema_invalid；解析/校验通过后统一转为 float。mock 正常与规则降级路径为 0.62，仅规则替身本身异常时安全兜底为 0.0 |
| evidence | str | 非空文本必须是非空且能在输入原文中逐字找到的连续子串；空文本/纯空白返回空字符串 | 不再采用模型给出的 evidence，也不固定截取前 12 个字符。normal 返回去除首尾空白的原文本身；其他标签优先返回包含该类别线索词的原文分句，未找到线索时回退为去除首尾空白的整段原文 |
| degraded | bool | 标识本次审核结果是否来自异常降级 | 纯 mock 正常运行、真实后端正常返回或重试后成功均为 false；真实后端不可用或模型输出持续不合法并回退规则时为 true |
| degrade_reason | str 或 null | 降级原因；未降级为 null | backend_unavailable：传输重试耗尽后回退；invalid_json：模型文本无法解析为 JSON 且重试耗尽；schema_invalid：字段/类型/枚举/范围不合法且重试耗尽 |
| attempts | int | 本次调用实际尝试的上游请求次数，至少为 1 | 成功首次返回为 1；重试后成功为实际尝试数；传输失败或非法输出重试耗尽后为累计总尝试数（传输层与解析层各自最多 1 + max_retries 次，混合故障时累计）。纯 mock 一次生成记为 1 |

mock 对一个被判定为 normal 的善意文本返回如下结构（示例来自实际调用，仅用于说明字段）：

```json
{"label": "normal", "confidence": 0.62, "evidence": "今晚七点图书馆自习，有人一起吗", "degraded": false, "degrade_reason": null, "attempts": 1}
```

结构化处理流程：moderate 通过 chat(messages) 获取模型文本，先尝试对完整文本执行 json.loads，若前后带说明文字则兼容截取第一个左花括号到最后一个右花括号；随后由 parse_moderation_payload 校验根节点必须是对象以及必填字段、label 枚举、confidence 数值与范围、evidence 字符串类型，附加的任意键不会进入返回结果。校验通过后仅保留三个业务字段，并由 extract_evidence(text, 预测 label) 重新生成原文证据。无法得到 JSON 对象时返回错误码 invalid_json，字段/类型/枚举/范围或根节点非对象返回 schema_invalid，两类错误均参与重试。

改造前后指标：reports/llm.json 与 reports/llm.md 记录 Accuracy 0.8250、Macro-F1 0.8091 与基线持平；证据可回溯由 96/200（48%）提升至 200/200（100%）。评测脚本为 python ml/train.py --llm，固定使用 data/texts.csv 前 200 条。

### 4.3 `LLMClient.explain(user_id, item_title, reason, evidence=None)`

- **入参**：`user_id: str`、`item_title: str`、`reason: str`（推荐依据草稿）；可选 `evidence: dict` 为 `recommend_explainer.build_reason_evidence` 生成的结构化可核验证据。在线推荐接口始终传入 `evidence`。
- **返回**：`str`，面向用户的中文推荐理由文本，不是 JSON；每条推荐的结构化证据由接口的 `reason_evidence` 字段单独返回。
- **带证据的正式路径**：`mock` 直接根据证据调用确定性生成函数 `compose_reason`，输出包含推荐内容标题、真实历史来源标题、相似度、贡献分与合计分的正式理由。真实后端仅允许依据给定证据改写，要求原样保留所有标题与四位小数数值、总字数不超过 `MAX_REASON_CHARS=260`；返回文本通过 `validate_reason` 的标题/计数/数值锚点校验才接受。
- **后置校验与回退**：真实模型输出若是空文本、超长、缺标题、改写错数值或编造来源，将被拒绝并回退为确定性证据表述；真实后端不可用时同样回退。最终落库或展示的 `reason` 始终通过证据锚点校验，调用详情记录在 `client.last_explain_meta`（是否接受模型输出、是否回退、是否后端降级及校验说明）。
- **重试与降级**：带证据路径复用 `chat` 的传输重试与离线回退；返回值仍是字符串，不携带审核元数据，可读取 `last_chat_meta` 与 `last_explain_meta`。
- **兼容路径**：`evidence=None` 时保留旧版通用改写行为，仅供历史调用兼容，标记 `last_explain_meta.validation="legacy_call_without_evidence"`；该路径不用于线上推荐，也不声明已完成事实验证。
- **名称约定**：推荐接口每条结果中的字段名保持 `reason`，其值为本方法返回的字符串；新增的结构化依据放在兼容字段 `reason_evidence`，不把 `reason` 改成对象。

### 4.4 异常处理、重试与降级（改造后）

- `chat` 在 `mock` 后端直接调用 `_mock`，不发起网络请求，`last_chat_meta` 记录 `degraded=false / attempts=1`。真实后端请求为 `POST {base_url}/chat/completions`，请求体包含 `model / messages / temperature / max_tokens`，以 `Authorization: Bearer {api_key}` 发送。
- 真实后端单次 `chat` 最多尝试 `1 + max_retries` 次（默认 3 次）。捕获 `URLError / TimeoutError / KeyError / IndexError / TypeError / ValueError` 等传输或响应结构异常后按 0.1、0.2 秒指数退避重试；中途成功则清除降级状态并记录实际尝试次数。全部失败后将 `last_chat_meta.degraded=true`、原因 `backend_unavailable`，返回 `_mock(messages)` 的离线规则结果。
- `moderate` 对每次模型文本执行 JSON 解析与字段校验。遇到非法 JSON 或字段不合法时最多重新请求 `max_retries` 次，同样采用指数退避；重试后得到合法结构化结果则 `degraded=false`，`attempts` 为实际请求次数。
- 若模型持续输出非法 JSON 或不合法字段，重试耗尽后调用离线规则 `_offline_moderation`：返回规则审核得到的真实业务标签与置信度，重新从原文抽取证据，并标记 `degraded=true`、`degrade_reason` 为最后一次错误码（invalid_json 或 schema_invalid）、`attempts` 为实际尝试总数。它不再把解析失败伪装为 `normal / 0.0 / ""`。
- 若离线规则替身本身被异常篡改而不能产生合法 JSON，则最后安全兜底为 `normal / 0.0` 且仍保留非空原文证据与降级标记；正常内置规则不会走到该分支。

<a id="web-pages"></a>
## 5. Web 页面、接口与字段（LLM/前端侧补充）

`app/static/index.html` 是单页原生 HTML/JS 应用，没有单独的前端路由。`GET /` 返回该页面，四个业务区块依次为 **身份（登录）/ 发布内容 / 推荐流 / 审核记录**；各区块通过页面内按钮和 `fetch('/api/...')` 协同工作。

### 5.1 四个页面区块

| 区块 | 控件 / DOM | 前端行为 | 调用接口 | 展示字段与当前限制 |
|---|---|---|---|---|
| 身份（登录） | 输入框 `#uid`（默认 `u0020`）、“进入社群”按钮、`#who` | `login()`：成功后显示“当前：{name}”并自动触发一次 `rec()`；失败 `alert(detail)` | `POST /api/login` | 请求/返回 `user_id / name`。没有密码、Cookie、Token 或服务端会话；默认演示用户为有 32 条历史交互、28 个未交互候选的 `u0020`，用于展示个性化可核验理由；冷启动可改填 `u0320` |
| 发布内容 | 输入框 `#txt`、“发布”按钮、结果区 `#auditBox`（`aria-live=polite`） | `publish()`：前端先去首尾空白，提交后分别展示“审核结果”和“审核证据”，显示置信度、已发布/已拦截；`degraded=true` 时显示“离线降级”徽标，清空输入框并刷新审核记录；失败 `alert(detail)` | `POST /api/publish` | 提交 `{text}`；读取 `audit.label / audit.confidence / audit.evidence / audit.degraded / audit.degrade_reason / audit.attempts / published`。明确显示“审核证据：「…」”，`normal` 也展示原文证据；`normal` 才显示“已发布”，其他显示“已拦截” |
| 推荐流 | `#k` 下拉（`5 / 10 / 20`，默认 `10`）、“刷新推荐”按钮、卡片容器 `#recs` | `rec()`：登录成功后自动调用，也可手动刷新；逐条渲染卡片；出错在卡片区显示 `detail` 或状态码 | `GET /api/recommend?user_id={uid}&k={k}` | 每张卡片显示标题、类别、推荐分数、“推荐理由：{reason}”；`reasonEvidenceHtml(reason_evidence)` 进一步列出“可核验依据”：历史交互数、正贡献条数、合计贡献分及贡献最高的来源物品、相似度、贡献与占比。冷启动/无正贡献显示诚实探索说明；动态证据文本经 `esc()` 转义。接口失败时显示错误文本，空列表显示“暂无可推荐的新内容” |
| 审核记录 | 表格 `#logs`，列为 内容 / 标签 / 置信度 / 审核证据 / 审核状态 | 页面加载执行 `logs()`，每次发布成功后也执行；取到列表后 `.reverse()`，最新记录显示在最上方 | `GET /api/audit?limit=15` | 每行显示 `text` 的前 26 个字符（超出加省略号）、`label` 标签、`confidence`、`evidence`；`degraded=true` 显示“离线降级”，否则显示“正常”。记录只存在服务进程内存，重启后为空 |
| 顶栏状态（非独立页面） | `#stat` | 加载时 `stats()`，之后每 15 秒刷新 | `GET /api/stats` | 实际只显示 `users / items / interactions / llm_model`；接口还返回 `llm_backend / warm_sec / cache_size / explain_cache_size`，页面暂未显示 |

### 5.2 HTTP 接口约定

| 方法与路径 | 请求 | 成功响应（JSON） | 主要错误 / 备注 |
|---|---|---|---|
| `GET /` | 无 | `200`，`text/html`，返回 `app/static/index.html` | `/static` 挂载静态目录；页面样式与脚本均内联在 HTML |
| `POST /api/login` | JSON：`{"user_id":"u0001"}` | `{"user_id":"u0001","name":"用户0001"}` | 用户须存在于 `data/users.csv`；否则 `404 {"detail":"user not found"}`，缺字段按空字符串处理同样失败 |
| `POST /api/publish` | JSON：`{"text":"..."}` | `{"audit":{"label":...,"confidence":...,"evidence":...,"degraded":bool,"degrade_reason":str或null,"attempts":int},"published":true 或 false}` | 服务端先 `strip()`；去除空白后长度 `<4` 返回 `400 {"detail":"text too short"}`；`published = (audit.label == "normal")`。每次成功调用都会追加审核记录，不论是否发布；审核元数据随 `audit` 一并返回并入库内存记录 |
| `GET /api/recommend` | Query：`user_id`（必填）、`k`（可选整数，默认 `10`） | `[{item_id,title,category,score,reason,reason_evidence}, ...]`，最多 `k` 条 | 原有六个字段名称与含义不变，新增 `reason_evidence` 结构化依据。用户不存在 `404 {"detail":"user not found"}`；缺 `user_id` 或 `k` 非整数等由 FastAPI 返回 `422`。单条接口未显式校验 `k` 的范围；候选已排除交互矩阵 `R` 中 `R[i, j] > 0` 的内容，`score` 为 ItemKNN 原始分数四舍五入到 4 位小数 |
| `POST /api/recommend_batch` | JSON：`{"user_ids":["u0001","u0002"],"k":10}` | `{"u0001":[...],"u0002":[...]}`，每个值为与单条推荐相同的对象数组 | `user_ids` 必须是长度 1–100 的非空列表，否则 `400 {"detail":"user_ids must be a non-empty list (<=100)"}`；`k` 必须能转为整数且 `>=1`，否则 `400 {"detail":"k must be an integer"}` 或 `{"detail":"k must be >= 1"}`；任一用户不存在返回 `404 {"detail":"user not found: <user_id>"}`；重复 `user_id` 只返回一次，结果按首次出现顺序排列 |
| `GET /api/audit` | Query：`limit`（整数，默认 `20`；前端传 `15`） | `[{text,label,confidence,evidence,degraded,degrade_reason,attempts}, ...]` | 返回 `ENGINE["audit"][-limit:]`：按发布先后追加，切片内由旧到新；前端再反转为新到旧。仅内存保存，无分页/持久化；`limit` 无范围校验 |
| `GET /api/stats` | 无 | `{"users":int,"items":int,"interactions":int,"llm_backend":str,"llm_model":str,"warm_sec":number 或 null,"cache_size":int,"explain_cache_size":int}` | 数据规模与后端字段沿用原有响应，实测 `users=320, items=60, interactions=5290, llm_backend="mock", llm_model="Qwen2.5-7B-Instruct"`；`warm_sec` 为启动预热秒数，`cache_size` 为推荐结果缓存当前键数，`explain_cache_size` 为解释缓存当前键数 |

`/api/audit` 的记录由 `/api/publish` 写入：后端保存 `{"text": text, **res}`，其中 `res` 是 `moderate(text)` 的返回对象，所以字段为 `text / label / confidence / evidence / degraded / degrade_reason / attempts`。

`/api/recommend` 的推荐理由已改为真实证据驱动：预计算阶段保存与 ItemKNN 打分一致的 top-k 截断相似度矩阵 `ENGINE["evidence_sim"]`；对用户 i 与推荐 j，计算 `contribution(i,k,j)=R[i,k]*S_eff[k,j]`，其总和等于推荐分数。`reason` 明确写出推荐标题、历史交互数、正贡献条数、合计贡献分及贡献最高的来源物品标题、相似度与贡献；`reason_evidence` 返回对应结构化明细（贡献来源 `item_id/title/category`、`similarity/contribution/share`、top-3 合计占比、其余正贡献、方法、top_k 等）。冷启动 `u0320` 诚实标记 `cold_start_exploration`，只说明默认候选顺序并以全站交互数作参考，不伪造个性化依据。完整定义、样例与全量核验见 `docs/recommend_explainability.md` 和 `reports/explainability_check.md`。

前端 `esc()` 对所有插入 `innerHTML` 的动态文本（用户发布内容、证据、推荐理由、贡献来源标题、类别与错误消息等）执行 HTML 转义；数字统一由 `fmt()` 保留格式。`u0020, k=10` 实测返回 10 条不同推荐，每条理由与明细通过锚点校验；`u0320, k=5` 返回 5 条冷启动探索说明；`u0001` 因全部内容已交互而显示空态。

推荐接口的性能现状：启动预热阶段拟合 ItemKNN，预计算完整评分矩阵 `S`、top-k 截断证据矩阵 `evidence_sim`、各用户按 `R[i, j] == 0` 过滤并排序后的候选列表，并批量预计算 UI 最大 `K=20` 范围的静态证据（`ENGINE["evidence_cache"]`）；更大的 `k` 首次出现时按需补齐。推荐结果缓存 `ENGINE["cache"]` 为有界 LRU，按 `user_id:k` 保存序列化 JSON，默认最多 2000 项；解释缓存 `ENGINE["explain_cache"]` 按 `(user_id, item_id)` 保存 `{reason, reason_evidence}`，默认最多 10000 项。两者均在启动时清空，未实现基于数据更新的主动失效。`/api/recommend_batch` 复用同一内部流程逐个用户生成/读取结果，返回相同的新对象结构。增加可核验证据计算与更长理由后已重新运行 `scripts/bench_recommend_p95.py`：审计参考实现不一致数仍为 0/320，最新冷/热 P95、批量加速与首次 `_warm` 预计算成本见 `reports/perf_recommend.md`。

候选不足 `k` 条时返回实际数量，没有未交互候选时返回空数组。按同步后的代码实测：`u0001` 的交互记录覆盖全部 60 条内容，排除已交互内容后返回空数组，属于预期结果；无交互记录的 `u0320` 不再返回空列表，请求 `k=5` 可返回 5 条候选。

<a id="confirmed-contracts"></a>
## 6. 已确认的接口约定（原“需队友确认”逐项答复）

以下三项由 LLM/前端侧确认，所确认内容仍为当前稳定接口约定；改造实现已按这些约定完成。

1. **推荐候选过滤 `R[i, j]`：确认 `== 0` 才符合“只保留未读候选”的设计意图，该约定已落实到同步后的实现。** `R` 是由交互日志构建的 0/1 隐式反馈矩阵，`R=1` 表示已交互，`R=0` 表示没有交互记录。早期基线在 `app/main.py` 使用 `R[i, j] > 0`，曾出现返回已交互内容、纯冷启动用户 `u0320` 返回空列表的问题；队友已在提交 `f9a9a02` 中修正为按 `R[i, j] == 0` 生成候选，并在启动预热阶段预计算候选列表。原“待修复缺陷”记录已随本次同步失效，接口约定保持为继续排除已交互内容。
2. **`moderate` 的三个字段名保持稳定：`label / confidence / evidence`，现已增加兼容的降级元数据。** 当前返回在上述三项外仅新增 `degraded / degrade_reason / attempts`，未删除或重命名旧字段。`label` 仍为四类枚举；`confidence` 为有限数值且校验在 `[0,1]`；`evidence` 对任何非空文本都非空且能在原文逐字找到，`normal` 亦返回原文作为已审阅证据，仅空文本返回空字符串。ML 报告继续使用 `r["evidence"]` 非空且 `r["evidence"] in text` 的校验，改造后由 96/200 提升到 200/200，下游字段兼容。
3. **推荐理由字段名保持 `reason`，现已新增兼容的结构化证据字段。** `/api/recommend` 每条对象继续保留 `item_id / title / category / score / reason`，`reason` 仍为字符串，前端继续渲染 `x.reason`；新增 `reason_evidence` 承载可核验明细，不改变原有字段类型。当前理由由真实交互贡献生成并经过 `validate_reason` 锚点校验，详见 `docs/recommend_explainability.md`。
