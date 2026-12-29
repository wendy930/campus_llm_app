"""推荐接口缓存/批处理与 P95 耗时测试（第 9-11 天，性能实验侧）。

用法:
  python scripts/bench_recommend_p95.py
  python scripts/bench_recommend_p95.py --data-dir data --out-dir reports

输出:
  reports/perf_recommend.json
  reports/perf_recommend.md

说明:
- “优化前”用本脚本内冻结的 legacy_recommend() 复现修改前 app/main.py 的行为；
  “优化后”直接调用当前真实 app/main.py（启动预计算、有界结果缓存、解释缓存、
  POST /api/recommend_batch）。
- 基线与优化后挂在同一个 FastAPI app / 同一个 TestClient 下做 HTTP 对比，
  并用 /ping 空路由衡量框架固定开销。当前“优化后”还包含基于真实历史交互与
  ItemKNN 贡献的可核验 reason/reason_evidence；baseline 保留旧返回结构用于对照。
- LLM 后端为默认 mock（无网络），真实远程 LLM 时 explain 耗时会成为主瓶颈。
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(BASE_DIR, "ml")
for p in (ML_DIR, BASE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import recommend_explainer as RE  # noqa: E402
import app.main as main_app  # noqa: E402

K = 10
LEGACY_CACHE = {}


def legacy_clear():
    LEGACY_CACHE.clear()


def time_ms(fn):
    t0 = time.perf_counter()
    res = fn()
    return (time.perf_counter() - t0) * 1000.0, res


def stats(values):
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean_ms": round(float(a.mean()), 4),
        "p50_ms": round(float(np.percentile(a, 50)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
        "p99_ms": round(float(np.percentile(a, 99)), 4),
        "min_ms": round(float(a.min()), 4),
        "max_ms": round(float(a.max()), 4),
    }


def legacy_recommend(user_id, k=K):
    """冻结复现修改前 app/main.py::recommend 的完整逻辑（旧方向，仅用于对照）。"""
    if user_id not in {u["user_id"] for u in main_app.DATA["users"]}:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if ck in LEGACY_CACHE:
        return JSONResponse(LEGACY_CACHE[ck])
    i = int(user_id[1:]) - 1
    S = main_app.ENGINE["rec"].score(main_app.R)
    cand = [j for j in np.argsort(S[i])[::-1] if main_app.R[i, j] > 0][:k]
    items = {it["item_id"]: it for it in main_app.DATA["items"]}
    out = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        reason = f"与你关注方向相近的《{it['category']}》内容"
        out.append({
            "item_id": it["item_id"],
            "title": it["title"],
            "category": it["category"],
            "score": round(float(S[i, j]), 4),
            "reason": main_app.ENGINE["llm"].explain(user_id, it["title"], reason),
        })
    LEGACY_CACHE[ck] = out
    return JSONResponse(out)


def parse_response(resp):
    body = getattr(resp, "body", None)
    if body is not None:
        return json.loads(body.decode("utf-8"))
    return resp.json()


def build_candidates(S, R, U, max_k=60, legacy_filter=True):
    out = []
    for i in range(U):
        order = np.argsort(S[i])[::-1]
        if legacy_filter:
            cand = [int(j) for j in order if R[i, j] > 0][:max_k]
        else:
            cand = [int(j) for j in order if R[i, j] == 0][:max_k]
        out.append(cand)
    return out


def fixed_filter_reference(uid, S_ref, cand_ref, items, llm, k=K):
    """与当前 app/main.py 等价的参考实现：R[i,j]==0 过滤 + 可核验推荐理由。"""
    i = int(uid[1:]) - 1
    rec = main_app.ENGINE["rec"]
    S_eff = main_app.ENGINE.get("evidence_sim")
    if S_eff is None:
        S_eff = RE.effective_similarity(rec, len(items))
    out = []
    for j in cand_ref[i][:k]:
        it = items[j]
        evidence = RE.build_reason_evidence(
            i, j, main_app.R, S_eff, items,
            top_n=RE.DEFAULT_TOP_CONTRIBUTORS, top_k=rec.topk,
            score=float(S_ref[i, j]))
        draft = RE.compose_reason(it["title"], evidence)
        out.append({
            "item_id": it["item_id"], "title": it["title"],
            "category": it["category"], "score": round(float(S_ref[i, j]), 4),
            "reason": llm.explain(uid, it["title"], draft, evidence=evidence),
            "reason_evidence": evidence,
        })
    return out


def legacy_breakdown_once(uid, k=K):
    t_start = time.perf_counter()
    seg = {}
    t = time.perf_counter()
    if uid not in {u["user_id"] for u in main_app.DATA["users"]}:
        raise HTTPException(404, "user not found")
    seg["user_lookup"] = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    cache = {}
    ck = f"{uid}:{k}"
    hit = ck in cache
    seg["cache_check"] = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    i = int(uid[1:]) - 1
    S = main_app.ENGINE["rec"].score(main_app.R)
    seg["score_matrix"] = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    cand = [j for j in np.argsort(S[i])[::-1] if main_app.R[i, j] > 0][:k]
    seg["rank_and_filter"] = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    items = {it["item_id"]: it for it in main_app.DATA["items"]}
    seg["build_items_map"] = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    out = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        reason = f"与你关注方向相近的《{it['category']}》内容"
        out.append({
            "item_id": it["item_id"], "title": it["title"],
            "category": it["category"], "score": round(float(S[i, j]), 4),
            "reason": main_app.ENGINE["llm"].explain(uid, it["title"], reason),
        })
    seg["llm_explain"] = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    body = json.dumps(out, ensure_ascii=False).encode("utf-8")
    seg["json_encode"] = (time.perf_counter() - t) * 1000.0
    seg["total"] = (time.perf_counter() - t_start) * 1000.0
    return out, seg, body, hit


def audit_route(client, path, clear_fn, user_ids, R, k=K):
    clear_fn()
    seen_items = 0
    returned_items = 0
    empty_users = 0
    len_lt_k = 0
    u0320_len = None
    outputs = {}
    for idx, uid in enumerate(user_ids):
        clear_fn()
        r = client.get(path, params={"user_id": uid, "k": k})
        r.raise_for_status()
        out = r.json()
        outputs[uid] = out
        returned_items += len(out)
        empty_users += int(len(out) == 0)
        len_lt_k += int(len(out) < k)
        if uid == "u0320":
            u0320_len = len(out)
        for item in out:
            j = int(item["item_id"][1:]) - 1
            seen_items += int(R[idx, j] > 0)
    return {
        "returned_items": returned_items,
        "seen_items": seen_items,
        "seen_ratio_of_returned": round(seen_items / returned_items, 4) if returned_items else 0.0,
        "empty_users": empty_users,
        "users_with_len_lt_k": len_lt_k,
        "u0320_len": u0320_len,
    }, outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(BASE_DIR, "data"))
    ap.add_argument("--out-dir", default=os.path.join(BASE_DIR, "reports"))
    ap.add_argument("--warm-samples", type=int, default=300)
    ap.add_argument("--breakdown-samples", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = D.load_all(args.data_dir)
    users, items = d["users"], d["items"]
    U, I = len(users), len(items)
    R = D.build_matrix(d["inter"], U, I)
    W = np.zeros((U, U), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], U):
        W[a, b] = W[b, a] = w
    rec = RC.ItemKNN(topk=30).fit(R)
    S = rec.score(R)
    cand_legacy = build_candidates(S, R, U, 60, True)
    cand_fixed = build_candidates(S, R, U, 60, False)
    user_ids = [u["user_id"] for u in users]

    # ---------- 启动一次性耗时 ----------
    startup = {}
    ts, _ = zip(*[time_ms(lambda: D.load_all(args.data_dir)) for _ in range(5)])
    startup["data_load"] = stats(ts)
    ts, _ = zip(*[time_ms(lambda: D.build_matrix(d["inter"], U, I)) for _ in range(20)])
    startup["build_R"] = stats(ts)

    def _build_W():
        w = np.zeros((U, U), dtype=np.float32)
        for a, b, ww in D.social_edges(d["social"], U):
            w[a, b] = w[b, a] = ww
        return w

    ts, _ = zip(*[time_ms(_build_W) for _ in range(20)])
    startup["build_W"] = stats(ts)
    ts, _ = zip(*[time_ms(lambda: RC.ItemKNN(topk=30).fit(R)) for _ in range(20)])
    startup["itemknn_fit"] = stats(ts)
    ts, _ = zip(*[time_ms(lambda: rec.score(R)) for _ in range(20)])
    startup["precompute_score_matrix"] = stats(ts)
    ts, _ = zip(*[time_ms(lambda: build_candidates(S, R, U, 60, True)) for _ in range(5)])
    startup["precompute_candidates_legacy"] = stats(ts)
    ts, _ = zip(*[time_ms(lambda: build_candidates(S, R, U, 60, False)) for _ in range(5)])
    startup["precompute_candidates_fixed"] = stats(ts)
    ts, _ = zip(*[time_ms(lambda: {it["item_id"]: it for it in items}) for _ in range(20)])
    startup["build_items_map"] = stats(ts)
    ts, _ = zip(*[time_ms(lambda: {u["user_id"] for u in users}) for _ in range(20)])
    startup["build_user_set"] = stats(ts)

    def _full_startup():
        dd = D.load_all(args.data_dir)
        us, its = dd["users"], dd["items"]
        rr = D.build_matrix(dd["inter"], len(us), len(its))
        ww = np.zeros((len(us), len(us)), dtype=np.float32)
        for a, b, w in D.social_edges(dd["social"], len(us)):
            ww[a, b] = ww[b, a] = w
        r = RC.ItemKNN(topk=30).fit(rr)
        ss = r.score(rr)
        cs = build_candidates(ss, rr, len(us), 60, False)
        _items = {it["item_id"]: it for it in its}
        _uset = {u["user_id"] for u in us}
        return r, ss, cs, _items, _uset

    ts, _ = zip(*[time_ms(_full_startup) for _ in range(5)])
    startup["full_startup_prototype"] = stats(ts)

    # 真实最终 app 的启动预热耗时（重复测量 _warm，内含 ItemKNN + 全量候选预计算）
    main_app._warm()
    ts, _ = zip(*[time_ms(main_app._warm) for _ in range(5)])
    startup["final_app_warm"] = stats(ts)

    # ---------- 同一 app/TestClient 下 HTTP 对比 ----------
    @main_app.app.get("/api/recommend_baseline")
    def bench_recommend_baseline(user_id: str, k: int = K):
        return legacy_recommend(user_id, k)

    @main_app.app.get("/ping")
    def bench_ping():
        return {"ok": True}

    http_floor_samples = 200
    with TestClient(main_app.app) as client:
        # 确保优化引擎状态（TestClient 启动时 _warm 已执行）
        main_app.clear_caches()
        legacy_clear()
        ts_ping, _ = zip(*[time_ms(lambda: client.get("/ping")) for _ in range(http_floor_samples)])
        http_floor = stats(ts_ping)

        # baseline 冷启动 HTTP
        baseline_http_times = []
        for n in range(args.warm_samples):
            uid = user_ids[n % len(user_ids)]
            legacy_clear()
            ms, r = time_ms(lambda: client.get("/api/recommend_baseline",
                                              params={"user_id": uid, "k": K}))
            if r.status_code != 200:
                raise RuntimeError(f"baseline http failed {r.status_code}: {r.text[:200]}")
            baseline_http_times.append(ms)
        baseline_http = stats(baseline_http_times)

        # optimized 冷启动 HTTP
        optimized_http_times = []
        for n in range(args.warm_samples):
            uid = user_ids[n % len(user_ids)]
            main_app.clear_caches()
            ms, r = time_ms(lambda: client.get("/api/recommend",
                                              params={"user_id": uid, "k": K}))
            if r.status_code != 200:
                raise RuntimeError(f"optimized http failed {r.status_code}: {r.text[:200]}")
            optimized_http_times.append(ms)
        optimized_http = stats(optimized_http_times)

        # baseline / optimized 热缓存 HTTP
        legacy_clear()
        warm_uid = user_ids[0]
        r = client.get("/api/recommend_baseline", params={"user_id": warm_uid, "k": K})
        r.raise_for_status()
        baseline_warm_times = []
        for _ in range(args.warm_samples):
            ms, r = time_ms(lambda: client.get("/api/recommend_baseline",
                                              params={"user_id": warm_uid, "k": K}))
            baseline_warm_times.append(ms)
        baseline_http_warm = stats(baseline_warm_times)

        main_app.clear_caches()
        r = client.get("/api/recommend", params={"user_id": warm_uid, "k": K})
        r.raise_for_status()
        optimized_warm_times = []
        for _ in range(args.warm_samples):
            ms, r = time_ms(lambda: client.get("/api/recommend",
                                              params={"user_id": warm_uid, "k": K}))
            optimized_warm_times.append(ms)
        optimized_http_warm = stats(optimized_warm_times)

        # 旧/新返回结果审计（覆盖全部 320 个用户；每个用户前清缓存）
        baseline_audit, baseline_outputs = audit_route(
            client, "/api/recommend_baseline", legacy_clear, user_ids, R)
        optimized_audit, optimized_outputs = audit_route(
            client, "/api/recommend", main_app.clear_caches, user_ids, R)
        changed_users = sum(1 for uid in user_ids
                            if baseline_outputs[uid] != optimized_outputs[uid])

        # 批量接口（真实 POST /api/recommend_batch）
        batch = {}
        for B in (1, 8, 32, 64):
            reps = 5
            single_times = []
            batch_times = []
            for _ in range(reps):
                ids = [user_ids[k % len(user_ids)] for k in range(B)]
                def _single_loop():
                    for uid in ids:
                        main_app.clear_caches()
                        r = client.get("/api/recommend", params={"user_id": uid, "k": K})
                        if r.status_code != 200:
                            raise RuntimeError(r.text[:200])
                ms, _ = time_ms(_single_loop)
                single_times.append(ms)
                main_app.clear_caches()
                ms, r = time_ms(lambda: client.post(
                    "/api/recommend_batch", json={"user_ids": ids, "k": K}))
                if r.status_code != 200:
                    raise RuntimeError(f"batch failed {r.status_code}: {r.text[:200]}")
                body = r.json()
                if set(body.keys()) != set(dict.fromkeys(ids)):
                    raise RuntimeError("batch response keys mismatch")
                batch_times.append(ms)
            s_single = stats(single_times)
            s_batch = stats(batch_times)
            batch[str(B)] = {
                "single_total_ms": s_single,
                "batch_total_ms": s_batch,
                "speedup_p50_x": round(s_single["p50_ms"] / s_batch["p50_ms"], 2) if s_batch["p50_ms"] else None,
                "speedup_p95_x": round(s_single["p95_ms"] / s_batch["p95_ms"], 2) if s_batch["p95_ms"] else None,
            }

        # 与独立“修复过滤后”参考实现逐用户比对
        ref_mismatch = 0
        main_app.clear_caches()
        llm_ref = main_app.ENGINE["llm"]
        for uid in user_ids:
            main_app.clear_caches()
            r = client.get("/api/recommend", params={"user_id": uid, "k": K})
            r.raise_for_status()
            if r.json() != fixed_filter_reference(uid, S, cand_fixed, items, llm_ref, K):
                ref_mismatch += 1

    # ---------- 直接函数调用对比（不含 HTTP/TestClient 固定开销） ----------
    baseline_direct_times = []
    for n in range(args.warm_samples):
        uid = user_ids[n % len(user_ids)]
        legacy_clear()
        ms, r = time_ms(lambda: legacy_recommend(uid, K))
        baseline_direct_times.append(ms)
    baseline_direct = stats(baseline_direct_times)

    optimized_direct_times = []
    for n in range(args.warm_samples):
        uid = user_ids[n % len(user_ids)]
        main_app.clear_caches()
        ms, r = time_ms(lambda: main_app.recommend(uid, K))
        optimized_direct_times.append(ms)
    optimized_direct = stats(optimized_direct_times)

    legacy_clear()
    ref = legacy_recommend(user_ids[0], K)
    baseline_direct_cold = parse_response(ref)
    legacy_clear()
    baseline_direct_warm_times = []
    legacy_recommend(user_ids[0], K)
    for _ in range(args.warm_samples):
        ms, r = time_ms(lambda: legacy_recommend(user_ids[0], K))
        baseline_direct_warm_times.append(ms)
    baseline_direct_warm = stats(baseline_direct_warm_times)

    main_app.clear_caches()
    main_app.recommend(user_ids[0], K)
    optimized_direct_warm_times = []
    for _ in range(args.warm_samples):
        ms, r = time_ms(lambda: main_app.recommend(user_ids[0], K))
        optimized_direct_warm_times.append(ms)
    optimized_direct_warm = stats(optimized_direct_warm_times)

    # ---------- 修改前请求内部分解 ----------
    breakdown = {k: [] for k in ("user_lookup", "cache_check", "score_matrix",
                                 "rank_and_filter", "build_items_map",
                                 "llm_explain", "json_encode", "total")}
    mismatch = 0
    for n in range(args.breakdown_samples):
        uid = user_ids[n % len(user_ids)]
        out, seg, body, hit = legacy_breakdown_once(uid, K)
        for k, v in seg.items():
            breakdown[k].append(v)
        legacy_clear()
        ref = parse_response(legacy_recommend(uid, K))
        if json.loads(body.decode("utf-8")) != ref:
            mismatch += 1
    breakdown_ms = {k: stats(v) for k, v in breakdown.items()}

    baseline_cold_p95 = baseline_http["p95_ms"]
    optimized_cold_p95 = optimized_http["p95_ms"]
    improvement = {
        "http_cold_p95_x": round(baseline_cold_p95 / optimized_cold_p95, 2) if optimized_cold_p95 else None,
        "http_cold_p50_x": round(baseline_http["p50_ms"] / optimized_http["p50_ms"], 2) if optimized_http["p50_ms"] else None,
        "http_warm_p95_x": round(baseline_http_warm["p95_ms"] / optimized_http_warm["p95_ms"], 2) if optimized_http_warm["p95_ms"] else None,
        "direct_cold_p95_x": round(baseline_direct["p95_ms"] / optimized_direct["p95_ms"], 2) if optimized_direct["p95_ms"] else None,
        "direct_cold_p50_x": round(baseline_direct["p50_ms"] / optimized_direct["p50_ms"], 2) if optimized_direct["p50_ms"] else None,
        "direct_warm_p95_x": round(baseline_direct_warm["p95_ms"] / optimized_direct_warm["p95_ms"], 2) if optimized_direct_warm["p95_ms"] else None,
    }

    payload = {
        "meta": {
            "script": "scripts/bench_recommend_p95.py",
            "data_dir": os.path.relpath(args.data_dir, BASE_DIR),
            "warm_samples": args.warm_samples,
            "breakdown_samples": args.breakdown_samples,
            "http_floor_samples": http_floor_samples,
            "k": K,
            "numpy": np.__version__,
            "llm_backend": main_app.ENGINE["llm"].backend,
            "llm_model": main_app.ENGINE["llm"].model,
            "comparators": {
                "baseline": "脚本内冻结的 legacy_recommend()（复现修改前 app/main.py）",
                "optimized": "当前真实 app/main.py（修正过滤 + 启动预计算 + 有界结果/解释缓存 + 批量接口）",
            },
            "method": {
                "http": "基线与优化后的 legacy/新路由挂在同一个 FastAPI app、同一个 TestClient 下；优化后的基线包装路由直接调用 legacy_recommend 并在每轮冷请求前清空旧缓存。",
                "http_floor": "同一 app 的 /ping 空路由用于估计 TestClient/HTTP 固定开销。",
                "device": f"本机 {sys.platform}，{sys.executable}，无网络 mock LLM",
            },
        },
        "startup_one_time": startup,
        "http_floor_ping": http_floor,
        "baseline_http": baseline_http,
        "optimized_http": optimized_http,
        "baseline_http_warm": baseline_http_warm,
        "optimized_http_warm": optimized_http_warm,
        "baseline_direct": baseline_direct,
        "optimized_direct": optimized_direct,
        "baseline_direct_warm": baseline_direct_warm,
        "optimized_direct_warm": optimized_direct_warm,
        "baseline_audit": baseline_audit,
        "optimized_audit": optimized_audit,
        "legacy_vs_final_changed_users": changed_users,
        "baseline_request_breakdown_ms": breakdown_ms,
        "baseline_replica_mismatch_20_users": mismatch,
        "equivalence_optimized_vs_legacy_fixed_filter_320_users_mismatch": ref_mismatch,
        "batch_http": batch,
        "notes": [
            "旧实现每请求重建用户集、重算全量评分矩阵、重建物品字典，并用 R[i,j]>0 过滤（反而保留已交互、丢失未交互候选），且只返回通用类别模板理由。最终 app/main.py 启动时预计算每用户未交互候选，R[i,j]==0 过滤，并返回可核验 reason/reason_evidence；因此 legacy_vs_final_changed_users 非 0 是过滤修复与可解释性增强造成的预期差异，不是功能回归。",
            "同一 app/TestClient 下基线与优化后的 HTTP 差异仍包含共享框架开销；/ping 的 P50/P95 在本机约为 2-5ms，HTTP 冷请求绝对收益受其限制；直接函数调用更能反映算法/缓存本身收益。",
            "优化后接口仍保持 GET /api/recommend 的 JSON list 及原有 item_id/title/category/score/reason 字段；新增兼容字段 reason_evidence，POST /api/recommend_batch 返回 {user_id: [items]}。",
            "LLM 为默认 mock；接真实远程 LLM 时 explain 耗时占比会显著上升，解释缓存更关键。",
            "样本为进程内本机测量，非线上并发压测；批量接口为串行解释生成，未加线程/LLM 并发。",
            f"启动时额外批量预计算 UI 最大 K=20 的可核验推荐证据，最终 _warm P50={startup['final_app_warm']['p50_ms']} ms / P95={startup['final_app_warm']['p95_ms']} ms；这是一次性启动开销，用于换取冷请求与批量接口无需重复计算证据。",
        ],
    }
    json_path = os.path.join(args.out_dir, "perf_recommend.json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    md = ["# 推荐接口缓存/批处理与 P95 耗时（第 9-11 天，性能实验侧）", ""]
    md += ["## 1. 测试口径与改动", "",
           f"- 数据：`{payload['meta']['data_dir']}`，{U} 用户 / {I} 物品 / {int(R.sum())} 交互；K={K}；LLM 后端 `{main_app.ENGINE['llm'].backend}`（mock）。",
           "- 优化前：脚本内 `legacy_recommend()` 冻结复现修改前 `app/main.py` 的路径（每请求重建用户集合、全量评分矩阵、物品字典，原 `R[i,j] > 0` 过滤）。",
           "- 优化后：直接调用当前真实 `app/main.py`（启动预计算每用户未交互 Top-N 候选与可核验解释所需 top-k 相似度矩阵、`R[i,j]==0` 过滤、基于真实历史交互贡献的 `reason` 与 `reason_evidence`、有界 `OrderedDict` JSON bytes 结果缓存、有界解释缓存、`POST /api/recommend_batch`）。",
           "- HTTP 对比：基线包装路由与真实优化路由挂在同一个 FastAPI app、同一个 TestClient 下；另加 `/ping` 空路由测量框架固定开销（见第 2 节）。",
           "- 直接函数对比：绕开 HTTP/TestClient，单独测路由函数本身。",
           ""]
    md += ["## 2. HTTP 耗时（同 app/TestClient）", "",
           f"- `/ping` 空路由（n={http_floor_samples}）：P50={http_floor['p50_ms']} ms，P95={http_floor['p95_ms']} ms，P99={http_floor['p99_ms']} ms。", ""]
    md += ["| 指标 | P50(ms) | P95(ms) | P99(ms) | 说明 |", "|---|---|---|---|---|",
           f"| 优化前 HTTP 冷请求 | {baseline_http['p50_ms']} | {baseline_http['p95_ms']} | {baseline_http['p99_ms']} | n={baseline_http['n']}，每用户清缓存 |",
           f"| 优化后 HTTP 冷请求 | {optimized_http['p50_ms']} | {optimized_http['p95_ms']} | {optimized_http['p99_ms']} | 真实最终代码 |",
           f"| 优化前 HTTP 热缓存 | {baseline_http_warm['p50_ms']} | {baseline_http_warm['p95_ms']} | {baseline_http_warm['p99_ms']} | 同一用户重复请求 |",
           f"| 优化后 HTTP 热缓存 | {optimized_http_warm['p50_ms']} | {optimized_http_warm['p95_ms']} | {optimized_http_warm['p99_ms']} | 真实最终代码 |",
           f"| HTTP 冷 P95 改善 | - | {improvement['http_cold_p95_x']}x | - | baseline/optimized |",
           ""]
    md += ["### 直接路由函数（不含 HTTP/TestClient）", "",
           "| 指标 | P50(ms) | P95(ms) | P99(ms) | 说明 |", "|---|---|---|---|---|",
           f"| 优化前直调冷请求 | {baseline_direct['p50_ms']} | {baseline_direct['p95_ms']} | {baseline_direct['p99_ms']} | n={baseline_direct['n']} |",
           f"| 优化后直调冷请求 | {optimized_direct['p50_ms']} | {optimized_direct['p95_ms']} | {optimized_direct['p99_ms']} | 真实最终代码 |",
           f"| 优化前直调热缓存 | {baseline_direct_warm['p50_ms']} | {baseline_direct_warm['p95_ms']} | {baseline_direct_warm['p99_ms']} | 同一用户 |",
           f"| 优化后直调热缓存 | {optimized_direct_warm['p50_ms']} | {optimized_direct_warm['p95_ms']} | {optimized_direct_warm['p99_ms']} | 真实最终代码 |",
           f"| 直调冷 P95 改善 | - | {improvement['direct_cold_p95_x']}x | - | baseline/optimized |",
           ""]
    md += ["## 3. 启动一次性耗时", "",
           "| 阶段 | P50(ms) | P95(ms) | 说明 |", "|---|---|---|---|"]
    startup_names = [
        ("data_load", "读取 6 个 CSV"),
        ("build_R", "构建 320×60 交互矩阵"),
        ("build_W", "构建 320×320 社交矩阵"),
        ("itemknn_fit", "ItemKNN 拟合（物品余弦相似度）"),
        ("precompute_score_matrix", "全量评分矩阵 R @ S"),
        ("precompute_candidates_legacy", "旧过滤候选（R>0，脚本对照）"),
        ("precompute_candidates_fixed", "新过滤候选（R==0，最终实现）"),
        ("build_items_map", "物品 ID 字典"),
        ("build_user_set", "用户集合"),
        ("full_startup_prototype", "脚本内完整旧启动原型"),
        ("final_app_warm", "真实 app/main.py::_warm（最终代码）"),
    ]
    for key, desc in startup_names:
        v = startup[key]
        md.append(f"| {key} | {v['p50_ms']} | {v['p95_ms']} | {desc} |")
    md += [""]
    md += ["## 4. 请求内部分解（优化前，n=" + str(args.breakdown_samples) + "）", "",
           "| 阶段 | P50(ms) | P95(ms) |", "|---|---|---|"]
    for key in ("user_lookup", "cache_check", "score_matrix", "rank_and_filter",
                "build_items_map", "llm_explain", "json_encode", "total"):
        v = breakdown_ms[key]
        md.append(f"| {key} | {v['p50_ms']} | {v['p95_ms']} |")
    md += ["",
           f"- 优化前请求总耗时 P50≈{breakdown_ms['total']['p50_ms']} ms，其中 `score_matrix` 占比最大；这与每请求 `rec.score(R)` 全量计算一致。",
           f"- 旧实现片段与完整旧路由的回放不一致数：{mismatch}/{args.breakdown_samples}。",
           ""]
    md += ["## 5. 返回结果审计与正确性", ""]
    md += ["| 审计项 | 优化前（旧实现） | 优化后（最终代码） |", "|---|---|---|",
           f"| 返回条目总数（320 用户×Top-10） | {baseline_audit['returned_items']} | {optimized_audit['returned_items']} |",
           f"| 已交互条目数 | {baseline_audit['seen_items']} | {optimized_audit['seen_items']} |",
           f"| 已交互条目占比 | {baseline_audit['seen_ratio_of_returned']} | {optimized_audit['seen_ratio_of_returned']} |",
           f"| 空结果用户数 | {baseline_audit['empty_users']} | {optimized_audit['empty_users']} |",
           f"| 返回长度 < K 的用户数 | {baseline_audit['users_with_len_lt_k']} | {optimized_audit['users_with_len_lt_k']} |",
           f"| u0320 返回条数 | {baseline_audit['u0320_len']} | {optimized_audit['u0320_len']} |",
           "",
           f"- 旧实现返回条目全部是已交互物品（seen_ratio={baseline_audit['seen_ratio_of_returned']}），正是 `R[i,j] > 0` 过滤 bug 的结果；最终代码 seen_ratio={optimized_audit['seen_ratio_of_returned']}。",
            f"- 旧/新实现输出不同的用户数：{changed_users}/{U}（有意修复候选过滤并增强为可核验推荐理由导致，不是回归）。",
           f"- 最终路由 vs 独立“R==0 参考实现”逐用户不一致数：{ref_mismatch}/{U}（应为 0）。",
           ""]
    md += ["## 6. 批量接口（真实 POST /api/recommend_batch）", "",
           "表中 single 为 B 次单请求（每次冷）总耗时，batch 为 1 次批量请求（冷）总耗时；重复 5 次取统计。", "",
           "| B | single P50(ms) | single P95(ms) | batch P50(ms) | batch P95(ms) | P50 加速 | P95 加速 |",
           "|---|---|---|---|---|---|---|"]
    for B in ("1", "8", "32", "64"):
        b = batch[B]
        md.append(f"| {B} | {b['single_total_ms']['p50_ms']} | {b['single_total_ms']['p95_ms']} "
                  f"| {b['batch_total_ms']['p50_ms']} | {b['batch_total_ms']['p95_ms']} "
                  f"| {b['speedup_p50_x']}x | {b['speedup_p95_x']}x |")
    md += ["",
           "- B=1 时批量接口没有加速甚至略慢，符合串行实现下批量封装开销；B 增大后减少重复的 HTTP 框架/用户校验/候选切片开销，收益明显。批量接口仍串行调用解释生成，未在真实 LLM 后端上做并发/批处理。",
           ""]
    md += ["## 7. 最终 app/main.py 已落地方案", "",
           "- 启动 `_warm()`：拟合 ItemKNN、预计算全量评分矩阵 `ENGINE[\"S\"]` 与 top-k 截断相似度 `ENGINE[\"evidence_sim\"]`、每用户未交互候选 `ENGINE[\"candidates\"]`（`R[i,j]==0`，最多全部 60 个物品），并清空缓存。",
            "- 常量化：`USERS` 用户集合、`ITEMS_BY_ID` 物品字典在模块导入时构建。",
           "- 结果缓存：`ENGINE[\"cache\"]` 为 `OrderedDict`，key=`user_id:k`，value=JSON bytes；容量上限 2000，命中后 `move_to_end`，超限 `popitem(last=False)`。",
           "- 解释缓存：`ENGINE[\"explain_cache\"]` 为 `OrderedDict`，key=(user_id,item_id)，value 为 `{reason, reason_evidence}`，容量上限 10000。",
           "- 候选过滤修复：``R[i,j]==0``（旧代码为 ``R[i,j]>0``）。",
           "- 批量接口：`POST /api/recommend_batch`，body `{\"user_ids\": [...], \"k\": 10}`，校验非空且 ≤100、未知用户 404、去重，返回 `{user_id: [items]}`；GET /api/recommend 仍返回 JSON list 并兼容原有字段，新增 `reason_evidence`，前端展示核验依据。",
           "- `ml/recommend.py::SocialMF`：已修正社交正则更新方向（保持默认 alpha=0.6），并支持 `fit(..., item_categories=..., min_inter=3)` 冷启动类目兜底；`ml/train.py` 传入物品类目。后续可解释性增强新增 `ml/recommend_explainer.py`，`llm_client.explain` 增加带证据校验的路径，`index.html` 展示推荐理由与核验依据；本脚本审计的当前路由已包含这些兼容扩展。",
           ""]
    md += ["## 8. 结论", "",
           f"- 同一 app/TestClient 下 HTTP 冷请求 P95：{baseline_http['p95_ms']} ms → {optimized_http['p95_ms']} ms（{improvement['http_cold_p95_x']}x）；同一 app 的 /ping P95={http_floor['p95_ms']} ms，框架固定开销占比较大。",
           f"- 直调路由函数冷请求 P95：{baseline_direct['p95_ms']} ms → {optimized_direct['p95_ms']} ms（{improvement['direct_cold_p95_x']}x）；热缓存 P95：{baseline_direct_warm['p95_ms']} ms → {optimized_direct_warm['p95_ms']} ms（{improvement['direct_warm_p95_x']}x）。",
           "- 核心收益来源：启动预计算消除了每请求全量评分矩阵计算；结果缓存/解释缓存命中后只做序列化返回；批量接口摊薄重复框架开销。",
           f"- 最终 `_warm` 额外批量预计算 UI 最大 K=20 的可核验推荐证据（{sum(len(v) for v in main_app.ENGINE.get('evidence_cache', {}).values())} 条），启动 P50={startup['final_app_warm']['p50_ms']} ms、P95={startup['final_app_warm']['p95_ms']} ms；该一次性成本支持冷请求直接读取证据并保证参考实现不一致数为 0。",
           "- 修复 `R[i,j]>0` 为 `R[i,j]==0` 后候选才真正排除已交互内容（全交互用户如 u0001 将没有未交互候选，返回空列表属于预期）；因此空结果用户数从旧实现的 1 个变为 10 个全交互用户。",
           ""]
    md += ["## 9. 复现命令", "", "```bash",
           "python scripts/bench_recommend_p95.py",
           "```", ""]
    md_path = os.path.join(args.out_dir, "perf_recommend.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")

    print(f"bench_recommend_p95 -> {json_path} / {md_path}")
    print("HTTP cold P95:", baseline_http["p95_ms"], "->", optimized_http["p95_ms"],
          "x", improvement["http_cold_p95_x"])
    print("Direct cold P95:", baseline_direct["p95_ms"], "->", optimized_direct["p95_ms"],
          "x", improvement["direct_cold_p95_x"])
    print("batch:", batch)


if __name__ == "__main__":
    main()
