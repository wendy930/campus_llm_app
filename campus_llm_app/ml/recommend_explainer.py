"""ItemKNN 推荐理由的可核验证据构造、生成与校验。

推荐分数约定为 ``S = R @ S_eff``，其中 ``S_eff`` 是与 ``ItemKNN.score``
完全一致的 top-k 截断后的物品相似度矩阵。对用户 i 与候选物品 j：

    contribution(i, k, j) = R[i, k] * S_eff[k, j]
    S[i, j] = sum_k contribution(i, k, j)

对 R[i, k] == 1 的历史交互 k，该式给出其对推荐分数 S[i, j] 的精确贡献。
本模块只读取真实交互矩阵与已拟合的相似度，不编造理由依据。
"""
import numpy as np

DEFAULT_TOP_CONTRIBUTORS = 3
MAX_REASON_CHARS = 260


def effective_similarity(model, n_items=None):
    """返回 ItemKNN 实际参与打分的 top-k 截断相似度矩阵。

    该矩阵与 ``model.score(R)`` 中的传播矩阵一致；保留在第 j 行的列是
    与物品 j 余弦相似度最高的 top-k 邻居（对角线物品自身已置零）。
    """
    if not hasattr(model, "S_"):
        raise TypeError("model must be a fitted ItemKNN with S_")
    # 保留拟合矩阵的原始数值类型（float32），确保与 ItemKNN.score 的
    # R @ S 使用完全相同的算术精度与四舍五入结果。
    sim = np.asarray(model.S_).copy()
    if n_items is not None and sim.shape != (n_items, n_items):
        raise ValueError("similarity matrix shape does not match item count")
    topk = getattr(model, "topk", sim.shape[0])
    for j in range(sim.shape[0]):
        if topk < sim.shape[0]:
            keep = np.argsort(sim[j])[::-1][:topk]
            mask = np.zeros(sim.shape[0], dtype=bool)
            mask[keep] = True
            sim[j, ~mask] = 0.0
    return sim


def _item_ref(item):
    return {"item_id": item["item_id"], "title": item["title"], "category": item["category"]}


def build_reason_evidence_batch(user_index, item_indices, R, S_effective, items,
                                top_n=DEFAULT_TOP_CONTRIBUTORS, top_k=None, scores=None):
    """向量化构造同一次推荐请求中多个候选的可核验依据（JSON 可序列化）。

    ``scores`` 可传入模型已计算并对外展示的各候选原始分数，用于保持同一舍入
    口径；省略时直接对各自贡献向量求和。单候选场景可调用
    :func:`build_reason_evidence`，两者使用同一实现。
    """
    n_users, n_items = R.shape
    if not 0 <= user_index < n_users:
        raise IndexError("user_index out of range")
    if S_effective.shape != (n_items, n_items):
        raise ValueError("S_effective shape must be (n_items, n_items)")
    if len(items) != n_items:
        raise ValueError("items length must equal n_items")
    if top_n < 1:
        raise ValueError("top_n must be >= 1")
    indices = [int(j) for j in item_indices]
    if any(j < 0 or j >= n_items for j in indices):
        raise IndexError("item_index out of range")
    if not indices:
        return []
    if scores is not None and len(scores) != len(indices):
        raise ValueError("scores length must equal item_indices length")

    row = R[user_index]
    history_mask = row > 0
    history_count = int(np.count_nonzero(history_mask))
    history_indices = np.flatnonzero(history_mask)
    col_indices = np.asarray(indices, dtype=int)
    # 一次矩阵乘法/广播得到本次请求全部候选的 [历史物品 × 候选] 贡献矩阵。
    contributions = row[history_indices, None] * S_effective[np.ix_(history_indices, col_indices)]
    raw_totals = contributions.sum(axis=0)
    popularities = np.count_nonzero(R[:, col_indices] > 0, axis=0)
    common = {
        "method": "ItemKNN cosine similarity * implicit interaction (top-k masked)",
        "top_k": int(top_k) if top_k is not None else None,
        "user_history_count": history_count,
    }
    results = []
    for col, item_index in enumerate(indices):
        item = items[item_index]
        raw_total = float(scores[col]) if scores is not None else float(raw_totals[col])
        contribution_total = float(raw_totals[col])
        evidence = {
            "type": "itemknn_contributions",
            **common,
            "recommended_item": _item_ref(item),
            "positive_contributor_count": 0,
            "total_score": round(raw_total, 4),
            "item_interaction_count": int(popularities[col]),
            "contributors": [],
            "top_contributors_share": 0.0,
            "other_positive_contribution": 0.0,
        }
        if history_count == 0:
            evidence.update({
                "type": "cold_start_exploration",
                "personalized": False,
                "ranking_basis": "default_zero_score_candidate_order",
            })
            results.append(evidence)
            continue
        positive_positions = np.flatnonzero(contributions[:, col] > 0)
        if positive_positions.size == 0 or contribution_total <= 0:
            evidence.update({
                "type": "no_positive_similarity_evidence",
                "personalized": False,
                "ranking_basis": "exploration_without_positive_similarity_contribution",
            })
            results.append(evidence)
            continue

        # 贡献降序；贡献相同时按历史物品编号升序，保证输出可重复。
        positive = sorted(
            (int(k) for k in history_indices[positive_positions]),
            key=lambda k: (-float(row[k] * S_effective[k, item_index]), k),
        )
        selected = positive[:top_n]
        rows = []
        selected_raw = 0.0
        for k in selected:
            contribution_raw = float(row[k] * S_effective[k, item_index])
            selected_raw += contribution_raw
            rows.append({
                "item_id": items[k]["item_id"],
                "title": items[k]["title"],
                "category": items[k]["category"],
                "similarity": round(float(S_effective[k, item_index]), 4),
                "contribution": round(contribution_raw, 4),
                "share": round(contribution_raw / raw_total, 4),
            })
        reported_total = round(raw_total, 4)
        reported_selected = round(sum(c["contribution"] for c in rows), 4)
        evidence.update({
            "personalized": True,
            "positive_contributor_count": len(positive),
            "contributors": rows,
            "top_contributors_share": round(selected_raw / raw_total, 4),
            # 其余正贡献按已四舍五入的报表值倒推，保证展示的各项之和与总分一致。
            "other_positive_contribution": round(max(reported_total - reported_selected, 0.0), 4),
        })
        results.append(evidence)
    return results


def build_reason_evidence(user_index, item_index, R, S_effective, items,
                          top_n=DEFAULT_TOP_CONTRIBUTORS, top_k=None, score=None):
    """从真实交互与相似度矩阵构造单条推荐的可核验依据（JSON 可序列化）。"""
    scores = None if score is None else [score]
    return build_reason_evidence_batch(
        user_index, [item_index], R, S_effective, items,
        top_n=top_n, top_k=top_k, scores=scores)[0]


def compose_reason(item_title, evidence):
    """根据证据生成确定性的正式中文理由；离线 mock 与校验失败回退使用。"""
    kind = evidence.get("type")
    if kind == "itemknn_contributions":
        tops = evidence["contributors"]
        parts = "；".join(
            f"《{c['title']}》（相似度{c['similarity']:.4f}，贡献{c['contribution']:.4f}）"
            for c in tops
        )
        return (
            f"为你推荐《{item_title}》：你曾交互的{evidence['user_history_count']}条内容中，"
            f"有{evidence['positive_contributor_count']}条对本推荐产生正贡献，"
            f"合计贡献{evidence['total_score']:.4f}分。贡献靠前的是{parts}。"
        )
    if kind == "cold_start_exploration":
        return (
            f"为你推荐《{item_title}》：你暂无历史交互记录，暂无法计算个性化相似度；"
            f"本条为系统按默认候选顺序提供的探索内容（该内容全站共有"
            f"{evidence['item_interaction_count']}次交互，仅作热度参考，不作为本条排序依据）。"
        )
    if kind == "no_positive_similarity_evidence":
        return (
            f"为你推荐《{item_title}》：你已有{evidence['user_history_count']}条历史交互，"
            f"但当前内容未获得有效的相似度正贡献，暂无法给出个性化匹配依据；"
            f"本条为补充探索候选。"
        )
    raise ValueError(f"unsupported reason evidence type: {kind!r}")


def validate_reason(reason, evidence):
    """校验理由文本是否忠实包含证据锚点，返回 (是否通过, 说明)。"""
    if not isinstance(reason, str):
        return False, "reason must be text"
    text = reason.strip()
    if not text:
        return False, "reason is empty"
    if len(text) > MAX_REASON_CHARS:
        return False, f"reason exceeds {MAX_REASON_CHARS} characters"
    item_title = evidence["recommended_item"]["title"]
    if item_title not in text:
        return False, "recommended item title missing"
    kind = evidence.get("type")
    if kind == "itemknn_contributions":
        checks = [
            str(evidence["user_history_count"]),
            str(evidence["positive_contributor_count"]),
            f"{evidence['total_score']:.4f}",
        ]
        for anchor in checks:
            if anchor not in text:
                return False, f"missing evidence anchor: {anchor}"
        for c in evidence["contributors"]:
            for anchor in (c["title"], f"{c['similarity']:.4f}", f"{c['contribution']:.4f}"):
                if str(anchor) not in text:
                    return False, f"missing contributor anchor: {anchor}"
        return True, "grounded anchors verified"
    if kind == "cold_start_exploration":
        for anchor in ("暂无历史交互", str(evidence["item_interaction_count"])):
            if anchor not in text:
                return False, f"missing cold-start anchor: {anchor}"
        return True, "cold-start evidence verified"
    if kind == "no_positive_similarity_evidence":
        for anchor in (str(evidence["user_history_count"]), "未获得有效的相似度正贡献"):
            if anchor not in text:
                return False, f"missing no-match anchor: {anchor}"
        return True, "no-positive-evidence explanation verified"
    return False, "unsupported evidence type"
