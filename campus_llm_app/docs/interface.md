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
## 2、分工与文件所有权

| 成员 | 负责模块 | 对应文件 | 对应必做项 |
|---|---|---|---|
| 我（ML/推荐侧） | 数据加载、分类、聚类、推荐、离线实验 | `ml/data.py`、`ml/supervised.py`、`ml/cluster.py`、`ml/recommend.py`、`ml/train.py`、`scripts/gen_data.py`、`reports/supervised.*`、`cluster.*`、`recommend.*` | 超参数实验、SocialMF/冷启动复现与改进、推荐缓存/P95 优化 |
| 队友（LLM/前端侧） | 大模型审核、Web 接口、前端展示 | `ml/llm_client.py`、`app/main.py`、`app/static/index.html`、`reports/llm.*` | 审核结构化 JSON、证据回溯修复、重试与离线降级、界面可解释性展示 |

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

## 需队友确认

1. `app/main.py:79` 候选过滤条件目前是 `R[i, j] > 0`，与注释“只保留未读候选”相反，确认是否改为 `== 0`。
2. `moderate` 返回字段名 `label / confidence / evidence` 是否保持稳定（ML 报告依赖 `evidence in text` 校验）。
3. 推荐理由字段名保持 `reason`。