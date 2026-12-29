"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
import recommend_explainer as RE  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

USERS = {u["user_id"] for u in DATA["users"]}
ITEMS_BY_ID = {it["item_id"]: it for it in DATA["items"]}
CACHE_MAX = 2000
EXPLAIN_CACHE_MAX = 10000
PRECOMPUTE_EVIDENCE_LIMIT = 20

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {
    "rec": None,
    "llm": llm_client.LLMClient(),
    "cache": OrderedDict(),
    "explain_cache": OrderedDict(),
    "S": None,
    "evidence_sim": None,
    "evidence_cache": {},
    "candidates": None,
    "audit": [],
}


def _cache_get(cache, key):
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return None


def _cache_put(cache, key, value, max_size):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


def clear_caches():
    """清空推荐结果缓存与解释缓存（启动/测试/基准使用）。"""
    ENGINE["cache"].clear()
    ENGINE["explain_cache"].clear()


@app.on_event("startup")
def _warm():
    t0 = time.time()
    rec = RC.ItemKNN(topk=30).fit(R)
    S = rec.score(R)
    evidence_sim = RE.effective_similarity(rec, N_I)
    max_k = N_I
    candidates = []
    for i in range(N_U):
        order = np.argsort(S[i])[::-1]
        candidates.append([int(j) for j in order if R[i, j] == 0][:max_k])
    # 证据只依赖静态交互矩阵、模型相似度与物品元数据：启动时按 UI 最大 K=20
    # 批量预计算；更大的 k 或未来动态数据在请求时按需补齐，不改变缓存语义。
    evidence_cache = {}
    for i, cand in enumerate(candidates):
        selected = cand[:PRECOMPUTE_EVIDENCE_LIMIT]
        if selected:
            evidence_list = RE.build_reason_evidence_batch(
                i, selected, R, evidence_sim, DATA["items"],
                top_n=RE.DEFAULT_TOP_CONTRIBUTORS, top_k=rec.topk,
                scores=[float(S[i, j]) for j in selected])
            evidence_cache[f"u{i + 1:04d}"] = dict(zip(selected, evidence_list))
    ENGINE["rec"] = rec
    ENGINE["S"] = S
    ENGINE["evidence_sim"] = evidence_sim
    ENGINE["evidence_cache"] = evidence_cache
    ENGINE["candidates"] = candidates
    clear_caches()
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


def _ensure_ready():
    if ENGINE["S"] is None or ENGINE["candidates"] is None:
        _warm()


def _recommend_body(user_id, k):
    """返回序列化后的推荐 JSON bytes；结果缓存为有界 LRU（OrderedDict）。"""
    _ensure_ready()
    ck = f"{user_id}:{k}"
    body = _cache_get(ENGINE["cache"], ck)
    if body is not None:
        return body
    i = int(user_id[1:]) - 1
    S = ENGINE["S"]
    S_eff = ENGINE["evidence_sim"]
    candidates = ENGINE["candidates"][i][:k]
    resolved = {}
    misses = []
    for j in candidates:
        it = ITEMS_BY_ID[f"i{j + 1:04d}"]
        ekey = (user_id, it["item_id"])
        cached = _cache_get(ENGINE["explain_cache"], ekey)
        if cached is not None:
            resolved[j] = cached
        else:
            misses.append((j, it, ekey))
    if misses:
        evidence_by_item = ENGINE["evidence_cache"].setdefault(user_id, {})
        missing_evidence = [j for j, _, _ in misses if j not in evidence_by_item]
        if missing_evidence:
            computed = RE.build_reason_evidence_batch(
                i, missing_evidence, R, S_eff, DATA["items"],
                top_n=RE.DEFAULT_TOP_CONTRIBUTORS, top_k=ENGINE["rec"].topk,
                scores=[float(S[i, j]) for j in missing_evidence])
            evidence_by_item.update(zip(missing_evidence, computed))
        for j, it, ekey in misses:
            evidence = evidence_by_item[j]
            draft = RE.compose_reason(it["title"], evidence)
            reason = ENGINE["llm"].explain(user_id, it["title"], draft, evidence=evidence)
            cached = {"reason": reason, "reason_evidence": evidence}
            _cache_put(ENGINE["explain_cache"], ekey, cached, EXPLAIN_CACHE_MAX)
            resolved[j] = cached
    out = []
    for j in candidates:
        it = ITEMS_BY_ID[f"i{j + 1:04d}"]
        cached = resolved[j]
        out.append({
            "item_id": it["item_id"],
            "title": it["title"],
            "category": it["category"],
            "score": round(float(S[i, j]), 4),
            "reason": cached["reason"],
            "reason_evidence": cached["reason_evidence"],
        })
    body = json.dumps(out, ensure_ascii=False).encode("utf-8")
    _cache_put(ENGINE["cache"], ck, body, CACHE_MAX)
    return body


@app.get("/")
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in USERS:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in USERS:
        raise HTTPException(404, "user not found")
    body = _recommend_body(user_id, k)
    return Response(content=body, media_type="application/json")


@app.post("/api/recommend_batch")
def recommend_batch(body: dict):
    """批量推荐: body = {"user_ids": [...], "k": 10}, 返回 {user_id: [items]}。"""
    user_ids = body.get("user_ids")
    if not isinstance(user_ids, list) or not user_ids or len(user_ids) > 100:
        raise HTTPException(400, "user_ids must be a non-empty list (<=100)")
    try:
        k = int(body.get("k", 10))
    except (TypeError, ValueError):
        raise HTTPException(400, "k must be an integer")
    if k < 1:
        raise HTTPException(400, "k must be >= 1")
    seen = set()
    result = {}
    for uid in user_ids:
        if uid not in USERS:
            raise HTTPException(404, f"user not found: {uid}")
        if uid in seen:
            continue
        seen.add(uid)
        result[uid] = json.loads(_recommend_body(uid, k).decode("utf-8"))
    return result


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"),
            "cache_size": len(ENGINE["cache"]),
            "explain_cache_size": len(ENGINE["explain_cache"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
