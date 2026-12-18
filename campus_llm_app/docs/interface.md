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
| wendy930 | ML/推荐侧 | 数据加载、分类、聚类、推荐、离线实验 | `ml/data.py`、`ml/supervised.py`、`ml/cluster.py`、`ml/recommend.py`、`ml/train.py`、`scripts/gen_data.py`、`reports/supervised.*`、`reports/cluster.*`、`reports/recommend.*` | 超参数实验、SocialMF/冷启动复现与改进、推荐缓存/P95 优化 |
| zzzztttxxr | LLM/前端侧 | 大模型审核与解释、Web 接口、前端展示 | `ml/llm_client.py`、`app/main.py`（LLM/推荐接口与展示相关部分）、`app/static/index.html`、`reports/llm.*`、`docs/interface.md`（LLM/前端接口部分） | 审核结构化 JSON、证据回溯修复、重试与离线降级、推荐理由与审核证据的界面展示 |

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

本节由 zzzztttxxr 根据 `ml/llm_client.py` 的实际代码与基线运行结果补充；只说明接口，不在文档阶段修改实现。

### 4.1 客户端构造与后端选择

```python
LLMClient(backend=None, base_url=None, model=None, api_key=None)
```

显式入参优先，其次读环境变量 `LLM_BACKEND / LLM_BASE_URL / LLM_MODEL / LLM_API_KEY`，最后取对应后端默认值；`backend` 会转成小写，`base_url` 去掉末尾 `/`。实例属性包括 `.backend`、`.model`、`.base_url`、`.api_key`、`.calls`。

| `LLM_BACKEND` | 代码内置默认 `base_url` | 代码内置默认 `model` | 说明 |
|---|---|---|---|
| `mock`（未设置时的默认） | 未在 `PROFILES` 中单独登记，实际回退到 `local` 的默认值 | `Qwen2.5-7B-Instruct` | 离线规则替身，不发起网络请求 |
| `dashscope` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen2.5-7b-instruct` | 百炼 OpenAI 兼容接口 |
| `deepseek` | `https://api.deepseek.com/v1` | `deepseek-chat` | DeepSeek API |
| `zhipu` | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-9b-chat` | 智谱开放平台 |
| `local` | `http://127.0.0.1:8000/v1` | `Qwen2.5-7B-Instruct` | 本地 vLLM 等 OpenAI 兼容服务 |
| `ollama` | `http://127.0.0.1:11434/v1` | `qwen2.5:7b` | 本地 Ollama；虽然模块顶部注释未列出，`PROFILES` 已支持 |

### 4.2 `LLMClient.moderate(text)`

- **入参**：`text: str`，待审核的原始文本。
- **返回**：Python `dict`。有效 JSON 路径下的业务字段名固定为 `label`、`confidence`、`evidence`，不再改名或改成嵌套对象。

| 字段 | 类型 | 接口约定 | 基线实际行为 |
|---|---|---|---|
| `label` | `str` | 四分类标签之一：`normal`、`ad`、`abuse`、`privacy` | `mock` 按 `微信/代写/刷单/返利/代理 → ad`、`脑子/笑死/滚/丢人/配 → abuse`、`身份证/手机号/住址/钥匙 → privacy`、否则 `normal` 的顺序判定 |
| `confidence` | 数值（通常为 `float`） | 置信度，应在 `0.0–1.0` | `mock` 正常路径固定为 `0.62`；JSON 解析失败路径固定为 `0.0`；真实模型返回值当前没有范围/类型校验 |
| `evidence` | `str` | 审核依据；非 `normal` 应为原文中可见的证据片段，`normal` 可为空字符串 | 由 `extract_evidence(text, label)` 生成：`normal` 返回 `""`；其他标签返回 `text[:12]`（原文前 12 个字符），并不保证是命中的触发词 |

基线 `mock` 成功返回示例：

```json
{"label": "ad", "confidence": 0.62, "evidence": "专业代写，期末论文包过，"}
```

正常内容示例：

```json
{"label": "normal", "confidence": 0.62, "evidence": ""}
```

当前流程：`moderate` 调用一次 `chat(messages)` 得到模型文本，截取第一个 `{` 到最后一个 `}` 后 `json.loads`；解析异常时对象变为 `{"label":"normal","confidence":0.0,"evidence":""}`，随后**无论模型返回什么都覆盖写入** `extract_evidence` 的结果。`reports/llm.json` 的 `evidence_in_text` 只统计 `evidence` 非空且是原文子串的样本，基线为 `96/200`。

### 4.3 `LLMClient.explain(user_id, item_title, reason)`

- **入参**：`user_id: str`（如 `u0001`）、`item_title: str`（被推荐内容标题）、`reason: str`（推荐依据）。
- **返回**：`str`，一句面向用户的中文推荐理由，不是 JSON。
- **提示词约束**：系统提示要求“用一句中文说明推荐理由，不超过 40 字，不要编造事实”；`max_tokens=64`。真实模型是否严格满足字数/事实约束当前没有后置校验。
- **基线 `mock` 行为**：从用户消息的 `依据: ` 后提取 `reason`，返回 `因为你关注{reason}，所以为你推荐。`；提取不到时使用 `相关内容`。例如 `reason="与你关注方向相近的《讲座信息》内容"` 时，实际返回 `因为你关注与你关注方向相近的《讲座信息》内容，所以为你推荐。`。
- **名称冻结**：推荐接口每条结果中的字段名保持 `reason`，其值为本方法返回的字符串。`explain` 自身的 `reason` 入参是“推荐依据”，不是最终展示文本。

### 4.4 失败与降级（基线现状）

- `chat` 在 `mock` 后端直接调用 `_mock`；真实后端请求为 `POST {base_url}/chat/completions`，请求体包含 `model / messages / temperature / max_tokens`，以 `Authorization: Bearer {api_key}` 发送。
- `chat` 捕获 `URLError / TimeoutError / KeyError / ValueError` 后返回 `self._mock(messages)`；因此**传输层离线降级已经有一部分**，但底层没有重试循环。
- `moderate` 的 JSON 解析失败没有重试，也不会显式重新调用 `_mock`，而是落入 `normal / 0.0 / ""`；真实模型返回字段缺失、类型错误等情况也没有独立校验。

<a id="web-pages"></a>
## 5. Web 页面、接口与字段（LLM/前端侧补充）

`app/static/index.html` 是单页原生 HTML/JS，没有单独的前端路由。`GET /` 返回这一份页面，四个业务区块依次是 **身份（登录）/ 发布内容 / 推荐流 / 审核记录**；区块之间靠页面内按钮和 `fetch('/api/...')` 联动。

### 5.1 四个页面区块

| 区块 | 控件 / DOM | 前端行为 | 调用接口 | 展示字段与当前限制 |
|---|---|---|---|---|
| 身份（登录） | 输入框 `#uid`（默认 `u0001`）、“进入社群”按钮、`#who` | `login()`：成功后显示“当前：{name}”并自动触发一次 `rec()`；失败 `alert(detail)` | `POST /api/login` | 请求/返回 `user_id / name`。没有密码、Cookie、Token 或服务端会话；只是选择已有用户，推荐接口也不要求先调用登录 |
| 发布内容 | 输入框 `#txt`、“发布”按钮、结果区 `#auditBox` | `publish()`：前端先去首尾空白，提交后展示审核标签、置信度、证据及“已发布/已拦截”，清空输入框并刷新审核记录；失败 `alert(detail)` | `POST /api/publish` | 提交 `{text}`；读取 `audit.label / audit.confidence / audit.evidence / published`。`normal` 才显示“已发布”，其他显示“已拦截” |
| 推荐流 | `#k` 下拉（`5 / 10 / 20`，默认 `10`）、“刷新推荐”按钮、卡片容器 `#recs` | `rec()`：登录成功后自动调用，也可手动刷新；逐条渲染卡片；出错在卡片区显示 `detail` 或状态码 | `GET /api/recommend?user_id={uid}&k={k}` | 每张卡片显示 `title`、`category`、`score`、`reason`；`item_id` 在数据中但未显示。接口失败时显示错误文本，空列表显示“暂无推荐” |
| 审核记录 | 表格 `#logs`，列为 内容 / 标签 / 置信度 / 证据 | 页面加载执行 `logs()`，每次发布成功后也执行；取到列表后 `.reverse()`，最新记录显示在最上方 | `GET /api/audit?limit=15` | 每行显示 `text` 的前 26 个字符、`label` 标签、`confidence`、`evidence`。记录只存在服务进程内存，重启后为空 |
| 顶栏状态（非独立页面） | `#stat` | 加载时 `stats()`，之后每 15 秒刷新 | `GET /api/stats` | 实际只显示 `users / items / interactions / llm_model`；接口还返回 `llm_backend / warm_sec / cache_size`，页面暂未显示 |

### 5.2 HTTP 接口约定

| 方法与路径 | 请求 | 成功响应（JSON） | 主要错误 / 备注 |
|---|---|---|---|
| `GET /` | 无 | `200`，`text/html`，返回 `app/static/index.html` | `/static` 挂载静态目录；页面样式与脚本均内联在 HTML |
| `POST /api/login` | JSON：`{"user_id":"u0001"}` | `{"user_id":"u0001","name":"用户0001"}` | 用户须存在于 `data/users.csv`；否则 `404 {"detail":"user not found"}`，缺字段按空字符串处理同样失败 |
| `POST /api/publish` | JSON：`{"text":"..."}` | `{"audit":{"label":...,"confidence":...,"evidence":...},"published":true 或 false}` | 服务端先 `strip()`；去除空白后长度 `<4` 返回 `400 {"detail":"text too short"}`；`published = (audit.label == "normal")`。每次成功调用都会追加审核记录，不论是否发布 |
| `GET /api/recommend` | Query：`user_id`（必填）、`k`（可选整数，默认 `10`） | `[{item_id,title,category,score,reason}, ...]`，最多 `k` 条 | 用户不存在 `404 {"detail":"user not found"}`；缺 `user_id` 或 `k` 非整数等由 FastAPI 返回 `422`。基线对 `k` 无范围校验；`score` 为 ItemKNN 原始分数四舍五入到 4 位小数 |
| `GET /api/audit` | Query：`limit`（整数，默认 `20`；前端传 `15`） | `[{text,label,confidence,evidence}, ...]` | 返回 `ENGINE["audit"][-limit:]`：按发布先后追加，切片内由旧到新；前端再反转为新到旧。仅内存保存，无分页/持久化；`limit` 无范围校验 |
| `GET /api/stats` | 无 | `{"users":int,"items":int,"interactions":int,"llm_backend":str,"llm_model":str,"warm_sec":number 或 null,"cache_size":int}` | 基线实测 `users=320, items=60, interactions=5290, llm_backend="mock", llm_model="Qwen2.5-7B-Instruct", warm_sec=0.0`；`cache_size` 是 `ENGINE["cache"]` 当前键数 |

`/api/audit` 的记录由 `/api/publish` 写入：后端保存 `{"text": text, **res}`，其中 `res` 是 `moderate(text)` 的返回对象，所以正常路径字段为 `text / label / confidence / evidence`。`/api/recommend` 的 `reason` 目前来自固定模板 `与你关注方向相近的《{category}》内容` 再交给 `explain` 改写；它不由推荐分数、交互记录或相似邻居等原始证据逐步生成。

<a id="confirmed-contracts"></a>
## 6. 已确认的接口约定（原“需队友确认”逐项答复）

以下三项由 LLM/前端侧确认；确认的是后续改造的稳定约定，本次文档提交没有改业务代码。

1. **推荐候选过滤 `R[i, j]`：确认 `== 0` 才符合“只保留未读候选”的设计意图。** `R` 是由交互日志构建的 0/1 隐式反馈矩阵，`R=1` 表示已交互，`R=0` 表示没有交互记录。当前 `app/main.py:79` 的 `R[i, j] > 0` 是待修复缺陷，会把已交互内容推荐回来。基线实测 `u0001, k=5` 返回的 5 条全部已交互；无交互记录的 `u0320` 返回空列表。后续应在 LLM/前端功能实现中改为 `== 0`（或等价的未交互判断），并重新验证排序、空结果与冷启动表现；不能只改注释来迁就错误实现。
2. **`moderate` 的三个字段名保持稳定：`label / confidence / evidence`。** 后续补 JSON 校验、重试与离线降级时可以增加不破坏兼容性的附加字段，但不得删除或重命名这三个字段。`label` 仍为四类枚举；`confidence` 保持数值；`evidence` 对非正常内容应是非空且能在原文逐字找到的片段，对 `normal` 允许为空字符串。ML 报告当前依赖 `r["evidence"]` 非空且 `r["evidence"] in text` 的校验，因此修复抽取逻辑时也要保持下游可读取。
3. **推荐理由字段名保持 `reason`。** `/api/recommend` 每条对象继续使用 `item_id / title / category / score / reason`，前端继续渲染 `x.reason`；`reason` 是字符串，不改成对象或改名为其他字段。后续若增加证据列表、命中原因等可解释性信息，应另行新增字段并向后兼容。

<a id="baseline-audit-notes"></a>
## 7. 基线核查疑点（只记录，尚未改代码）

以下是第 1–2 天只读走查与基线实跑发现的问题，留给后续实现阶段逐条修复并记录依据。

1. **证据抽取名不副实，且真实模型/规则替身的命中证据被覆盖。** `extract_evidence` 的注释要求“命中关键词所在的连续片段、尽量覆盖命中词”，实现却是非 `normal` 一律 `text[:12]`、`normal` 恒为空；前缀虽是原文子串，却未必包含触发标签的词。`_mock` 用 `EVIDENCE_PAT` 算出的候选证据，在 `moderate` 末尾被无条件覆盖，所以规则替身的命中片段实际不会返回。基线 `96/200` 统计的是非空且可在原文找到的字符串数，不等于 200 条都有好的触发证据。
2. **解析失败无重试，降级不完整。** `chat` 只有一次远端请求；仅在指定异常时回退到 `_mock`。`moderate` 对模型文本只执行一次 `json.loads`，失败直接落成 `normal / 0.0 / ""`：既没有重新请求或重试，也没有把解析失败显式降级为离线规则审核，且会把“解析失败”伪装成低置信度的正常内容。字段缺失/类型错误、非法标签、置信度越界也没有校验。后续应区分网络失败与解析失败，重试后仍失败再走可追溯的离线降级，并保留稳定字段。
3. **`mock` 的默认元数据混用了 `local` 配置。** `PROFILES` 没有 `mock` 键，构造函数回退到 `PROFILES["local"]`，所以 `LLMClient().backend == "mock"`，但 `.model == "Qwen2.5-7B-Instruct"`、`.base_url == "http://127.0.0.1:8000/v1"`。这解释了为什么离线实际走规则，报告与 `/api/stats` 却显示 `model=Qwen2.5-7B-Instruct`；后续报告不应把它当成真实调用了 Qwen 的证据。
4. **发布的“进入推荐池”与实际行为不符。** `/api/publish` 的注释及界面文案称审核通过后进入推荐池，但实现只把结果追加到内存 `ENGINE["audit"]` 并返回 `published`；没有写入 `DATA["items"] / DATA["inter"]`、`R` 或推荐引擎。因此 `published: true` 目前只表示审核为 `normal`，不代表已出现在推荐结果里。
5. **推荐过滤逻辑、理由与缓存仍需完善。** `app/main.py:79` 的 `>0` 与“只保留未读候选”冲突，已实测会返回已交互内容且纯冷启动用户为空列表。推荐 docstring 声称附“可核验的理由”，实际是固定的类别模板再经 `explain` 改写，所有同类内容理由相同，未提供可逐条核验的交互或模型证据；这属于后续可解释性改造要点。缓存方面，当前只有 `ENGINE["cache"]` 对完整响应按 `user_id:k` 做进程内字典缓存：命中直接返回、未命中重新计算整张评分矩阵并逐条调用解释；没有 TTL、容量上限或失效策略，业务实现代码中也未检索到批处理逻辑或批处理接口。因此后续“增加缓存与批处理”应在现有朴素缓存基础上做可测量的优化，并先记录优化前 P95 分解。
6. **给 ML/推荐侧的环境复现提醒。** 本轮以 Python 3.13.9、numpy 2.5.4 实跑 `python ml/train.py --all`，LLM 指标与提交的 `reports/llm.*` 完全一致；但 `logreg` 多项结果、MF、SocialMF 的 P@10/R@10 与已提交报告或任务书基线不一致，`cluster` 基线复现为 `k=2, silhouette=0.1432`（报告原值也为 `0.1432`，任务书写的 `0.2712` 不同）。本轮仅记录，未改 ML 代码、数据或历史报告；后续应固定环境、种子与输出文件，查清差异后再写入正式报告。
