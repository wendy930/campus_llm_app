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
| wendy930 | ML/推荐侧 | 数据加载、分类、聚类、推荐、离线实验、性能优化 | `ml/data.py`、`ml/supervised.py`、`ml/cluster.py`、`ml/recommend.py`、`ml/train.py`、`scripts/gen_data.py`、`scripts/check_data.py`、`scripts/exp_*.py`、`scripts/bench_recommend_p95.py`、`reports/supervised.*`、`reports/cluster.*`、`reports/recommend.*`、`reports/data_check.md`、`reports/exp_*`、`reports/perf_recommend.*` | 数据与特征工程、超参数实验、SocialMF/冷启动复现与改进、推荐缓存与批处理、P95 优化 |
| zzzztttxxr | LLM/前端侧 | 大模型审核与解释、Web 接口、前端展示、LLM 侧数据核对 | `ml/llm_client.py`、`app/main.py`（LLM/推荐接口与展示相关部分）、`app/static/index.html`、`reports/llm.*`、`docs/interface.md`（LLM/前端接口部分）、`docs/data_spec.md`（LLM 数据依赖部分）、`docs/llm_data_check.md` | 审核结构化 JSON、证据回溯修复、重试与离线降级、LLM 数据依赖核对、推荐理由与审核证据的界面展示 |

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

本节由 zzzztttxxr 根据 `ml/llm_client.py` 的实际代码与基线运行结果补充，仅用于说明接口；文档修订阶段不修改业务实现。

### 4.1 客户端构造与后端选择

```python
LLMClient(backend=None, base_url=None, model=None, api_key=None)
```

参数解析优先级为：显式入参、环境变量 `LLM_BACKEND / LLM_BASE_URL / LLM_MODEL / LLM_API_KEY`、对应后端默认值。`backend` 会转换为小写，`base_url` 会移除末尾的 `/`。实例属性包括 `.backend`、`.model`、`.base_url`、`.api_key`、`.calls`。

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

返回 Python 字典（dict）。在模型返回有效 JSON 的情况下，业务字段固定为 label、confidence、evidence 三项，接口约定不更名、不嵌套。

| 字段 | 类型 | 接口约定 | 基线实际行为 |
|---|---|---|---|
| label | str | 四分类标签之一：normal、ad、abuse、privacy | mock 使用固定的内置关键词规则，按 ad（营销引流类）、abuse（言语攻击类）、privacy（隐私泄露类）的先后顺序匹配；命中某一类别后返回该类标签，三类均未命中时返回 normal。为避免文档中出现敏感词，本文不列举规则关键词原文 |
| confidence | 数值（通常为 float） | 置信度，应在 0.0–1.0 | mock 正常路径固定为 0.62；JSON 解析失败路径固定为 0.0；真实模型返回值当前没有范围或类型校验 |
| evidence | str | 审核依据；非 normal 应为原文中可见的证据片段，normal 可为空字符串 | 由 extract_evidence(text, label) 生成：normal 返回空字符串；其他标签返回 text[:12]（原文前 12 个字符），不保证覆盖实际触发标签的关键词 |

基线 mock 对一个被判定为 normal 的善意文本返回如下结构（示例仅用于说明字段，不代表真实审核记录）：

```json
{"label": "normal", "confidence": 0.62, "evidence": ""}
```

基线处理流程如下：moderate 调用一次 chat(messages) 获取模型文本，截取第一个左花括号到最后一个右花括号后执行 json.loads；若解析异常，对象取值为 label 为 normal、confidence 为 0.0、evidence 为空字符串。随后实现统一使用 extract_evidence 的返回值覆盖 evidence 字段。reports/llm.json 中的 evidence_in_text 只统计 evidence 非空且为原文子串的样本，基线为 96/200。

### 4.3 `LLMClient.explain(user_id, item_title, reason)`

- **入参**：`user_id: str`（如 `u0001`）、`item_title: str`（被推荐内容标题）、`reason: str`（推荐依据）。
- **返回**：`str`，一句面向用户的中文推荐理由，不是 JSON。
- **提示词约束**：系统提示要求“用一句中文说明推荐理由，不超过 40 字，不要编造事实”；`max_tokens=64`。真实模型是否严格满足字数/事实约束当前没有后置校验。
- **基线 `mock` 行为**：从用户消息的 `依据: ` 后提取 `reason`，返回 `因为你关注{reason}，所以为你推荐。`；提取不到时使用 `相关内容`。例如 `reason="与你关注方向相近的《讲座信息》内容"` 时，实际返回 `因为你关注与你关注方向相近的《讲座信息》内容，所以为你推荐。`。
- **名称约定**：推荐接口每条结果中的字段名保持 `reason`，其值为本方法返回的字符串。`explain` 自身的 `reason` 入参表示“推荐依据”，并非最终展示文本。

### 4.4 异常处理与降级（基线现状）

- `chat` 在 `mock` 后端直接调用 `_mock`；真实后端请求为 `POST {base_url}/chat/completions`，请求体包含 `model / messages / temperature / max_tokens`，以 `Authorization: Bearer {api_key}` 发送。
- `chat` 捕获 `URLError / TimeoutError / KeyError / ValueError` 后返回 `self._mock(messages)`。当前已具备传输层异常时的离线回退能力，但尚未实现重试机制。
- `moderate` 的 JSON 解析失败不会触发重试，也不会主动切换至 `_mock` 重新审核，而是返回 `normal / 0.0 / ""`；对于真实模型返回字段缺失、类型错误等情况，当前同样没有独立校验。

<a id="web-pages"></a>
## 5. Web 页面、接口与字段（LLM/前端侧补充）

`app/static/index.html` 是单页原生 HTML/JS 应用，没有单独的前端路由。`GET /` 返回该页面，四个业务区块依次为 **身份（登录）/ 发布内容 / 推荐流 / 审核记录**；各区块通过页面内按钮和 `fetch('/api/...')` 协同工作。

### 5.1 四个页面区块

| 区块 | 控件 / DOM | 前端行为 | 调用接口 | 展示字段与当前限制 |
|---|---|---|---|---|
| 身份（登录） | 输入框 `#uid`（默认 `u0001`）、“进入社群”按钮、`#who` | `login()`：成功后显示“当前：{name}”并自动触发一次 `rec()`；失败 `alert(detail)` | `POST /api/login` | 请求/返回 `user_id / name`。没有密码、Cookie、Token 或服务端会话；仅用于选择已有用户，推荐接口不要求先调用登录 |
| 发布内容 | 输入框 `#txt`、“发布”按钮、结果区 `#auditBox` | `publish()`：前端先去首尾空白，提交后展示审核标签、置信度、证据及“已发布/已拦截”，清空输入框并刷新审核记录；失败 `alert(detail)` | `POST /api/publish` | 提交 `{text}`；读取 `audit.label / audit.confidence / audit.evidence / published`。`normal` 才显示“已发布”，其他显示“已拦截” |
| 推荐流 | `#k` 下拉（`5 / 10 / 20`，默认 `10`）、“刷新推荐”按钮、卡片容器 `#recs` | `rec()`：登录成功后自动调用，也可手动刷新；逐条渲染卡片；出错在卡片区显示 `detail` 或状态码 | `GET /api/recommend?user_id={uid}&k={k}` | 每张卡片显示 `title`、`category`、`score`、`reason`；`item_id` 在数据中但未显示。接口失败时显示错误文本，空列表显示“暂无推荐” |
| 审核记录 | 表格 `#logs`，列为 内容 / 标签 / 置信度 / 证据 | 页面加载执行 `logs()`，每次发布成功后也执行；取到列表后 `.reverse()`，最新记录显示在最上方 | `GET /api/audit?limit=15` | 每行显示 `text` 的前 26 个字符、`label` 标签、`confidence`、`evidence`。记录只存在服务进程内存，重启后为空 |
| 顶栏状态（非独立页面） | `#stat` | 加载时 `stats()`，之后每 15 秒刷新 | `GET /api/stats` | 实际只显示 `users / items / interactions / llm_model`；接口还返回 `llm_backend / warm_sec / cache_size / explain_cache_size`，页面暂未显示 |

### 5.2 HTTP 接口约定

| 方法与路径 | 请求 | 成功响应（JSON） | 主要错误 / 备注 |
|---|---|---|---|
| `GET /` | 无 | `200`，`text/html`，返回 `app/static/index.html` | `/static` 挂载静态目录；页面样式与脚本均内联在 HTML |
| `POST /api/login` | JSON：`{"user_id":"u0001"}` | `{"user_id":"u0001","name":"用户0001"}` | 用户须存在于 `data/users.csv`；否则 `404 {"detail":"user not found"}`，缺字段按空字符串处理同样失败 |
| `POST /api/publish` | JSON：`{"text":"..."}` | `{"audit":{"label":...,"confidence":...,"evidence":...},"published":true 或 false}` | 服务端先 `strip()`；去除空白后长度 `<4` 返回 `400 {"detail":"text too short"}`；`published = (audit.label == "normal")`。每次成功调用都会追加审核记录，不论是否发布 |
| `GET /api/recommend` | Query：`user_id`（必填）、`k`（可选整数，默认 `10`） | `[{item_id,title,category,score,reason}, ...]`，最多 `k` 条 | 用户不存在 `404 {"detail":"user not found"}`；缺 `user_id` 或 `k` 非整数等由 FastAPI 返回 `422`。单条接口未显式校验 `k` 的范围；候选已排除交互矩阵 `R` 中 `R[i, j] > 0` 的内容，`score` 为 ItemKNN 原始分数四舍五入到 4 位小数 |
| `POST /api/recommend_batch` | JSON：`{"user_ids":["u0001","u0002"],"k":10}` | `{"u0001":[...],"u0002":[...]}`，每个值为与单条推荐相同的对象数组 | `user_ids` 必须是长度 1–100 的非空列表，否则 `400 {"detail":"user_ids must be a non-empty list (<=100)"}`；`k` 必须能转为整数且 `>=1`，否则 `400 {"detail":"k must be an integer"}` 或 `{"detail":"k must be >= 1"}`；任一用户不存在返回 `404 {"detail":"user not found: <user_id>"}`；重复 `user_id` 只返回一次，结果按首次出现顺序排列 |
| `GET /api/audit` | Query：`limit`（整数，默认 `20`；前端传 `15`） | `[{text,label,confidence,evidence}, ...]` | 返回 `ENGINE["audit"][-limit:]`：按发布先后追加，切片内由旧到新；前端再反转为新到旧。仅内存保存，无分页/持久化；`limit` 无范围校验 |
| `GET /api/stats` | 无 | `{"users":int,"items":int,"interactions":int,"llm_backend":str,"llm_model":str,"warm_sec":number 或 null,"cache_size":int,"explain_cache_size":int}` | 数据规模与后端字段沿用原有响应，实测 `users=320, items=60, interactions=5290, llm_backend="mock", llm_model="Qwen2.5-7B-Instruct"`；`warm_sec` 为启动预热秒数，`cache_size` 为推荐结果缓存当前键数，`explain_cache_size` 为解释缓存当前键数 |

`/api/audit` 的记录由 `/api/publish` 写入：后端保存 `{"text": text, **res}`，其中 `res` 是 `moderate(text)` 的返回对象，所以正常路径字段为 `text / label / confidence / evidence`。`/api/recommend` 的 `reason` 目前来自固定模板 `与你关注方向相近的《{category}》内容`，再交由 `explain` 生成展示文本；当前理由并非由推荐分数、交互记录或相似邻居等可核验证据逐项生成。

推荐接口的性能优化现状：启动预热阶段拟合 ItemKNN，预计算完整评分矩阵 `S` 与各用户按 `R[i, j] == 0` 过滤并排序后的候选列表；推荐结果缓存 `ENGINE["cache"]` 为有界 LRU，按 `user_id:k` 保存序列化 JSON，默认最多 2000 项；解释缓存 `ENGINE["explain_cache"]` 按 `(user_id, item_id)` 保存理由文本，默认最多 10000 项。两者均在启动时清空，未实现基于数据更新的主动失效。`/api/recommend_batch` 复用同一内部流程逐个用户生成/读取结果，属于接口级批处理，不改变单条返回结构。

候选不足 `k` 条时返回实际数量，没有未交互候选时返回空数组。按同步后的代码实测：`u0001` 的交互记录覆盖全部 60 条内容，排除已交互内容后返回空数组，属于预期结果；无交互记录的 `u0320` 不再返回空列表，请求 `k=5` 可返回 5 条候选。

<a id="confirmed-contracts"></a>
## 6. 已确认的接口约定（原“需队友确认”逐项答复）

以下三项由 LLM/前端侧确认，所确认内容为后续改造的稳定接口约定；本次文档修订不涉及业务代码。

1. **推荐候选过滤 `R[i, j]`：确认 `== 0` 才符合“只保留未读候选”的设计意图，该约定已落实到同步后的实现。** `R` 是由交互日志构建的 0/1 隐式反馈矩阵，`R=1` 表示已交互，`R=0` 表示没有交互记录。早期基线在 `app/main.py` 使用 `R[i, j] > 0`，曾出现返回已交互内容、纯冷启动用户 `u0320` 返回空列表的问题；队友已在提交 `f9a9a02` 中修正为按 `R[i, j] == 0` 生成候选，并在启动预热阶段预计算候选列表。原“待修复缺陷”记录已随本次同步失效，接口约定保持为继续排除已交互内容。
2. **`moderate` 的三个字段名保持稳定：`label / confidence / evidence`。** 后续补充 JSON 校验、重试与离线降级机制时，可以增加不破坏兼容性的附加字段，但不得删除或重命名这三个字段。`label` 仍为四类枚举；`confidence` 保持数值；`evidence` 对非正常内容应是非空且能在原文逐字找到的片段，对 `normal` 允许为空字符串。ML 报告当前依赖 `r["evidence"]` 非空且 `r["evidence"] in text` 的校验，因此修复抽取逻辑时也应确保下游校验兼容。
3. **推荐理由字段名保持 `reason`。** `/api/recommend` 每条对象继续使用 `item_id / title / category / score / reason`，前端继续渲染 `x.reason`；`reason` 保持为字符串，不改为对象或更名。后续若增加证据列表、命中原因等可解释性信息，应另行新增字段并保持向后兼容。
