"""推荐理由可核验性检查脚本（离线复现，不修改数据）。

用法（在项目根目录 campus_llm_app/ 下）：
    python scripts/check_explainability.py

检查当前真实 app/main.py 推荐链路对全部 320 个用户、Top-10 返回的每条推荐：
1. reason 是否通过 recommend_explainer.validate_reason 的证据锚点校验；
2. itemknn_contributions 理由中的历史物品是否确为该用户交互过的内容；
3. similarity / contribution / total_score 是否与 ItemKNN top-k 截断矩阵一致；
4. 冷启动或无正贡献用户是否诚实返回探索候选，而非编造个性化依据。

输出：reports/explainability_check.json 与 reports/explainability_check.md
"""
import json
import os
import sys
from collections import Counter

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(BASE_DIR, "ml")
for path in (ML_DIR, BASE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import recommend_explainer as RE  # noqa: E402
import app.main as main_app  # noqa: E402

K = 10
OUT_DIR = os.path.join(BASE_DIR, "reports")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    main_app._warm()
    main_app.clear_caches()
    R = main_app.R
    items = main_app.DATA["items"]
    S_eff = main_app.ENGINE["evidence_sim"]
    user_ids = [u["user_id"] for u in main_app.DATA["users"]]

    type_counts = Counter()
    validation_failures = []
    contribution_mismatches = []
    evidence_mismatches = []
    empty_users = []
    reasons = []
    contributor_rows = 0
    warm_top_shares = []
    examples = {}

    for uid in user_ids:
        out = json.loads(main_app._recommend_body(uid, K).decode("utf-8"))
        if not out:
            empty_users.append(uid)
            continue
        i = int(uid[1:]) - 1
        for rank, row in enumerate(out, 1):
            ev = row["reason_evidence"]
            kind = ev["type"]
            type_counts[kind] += 1
            reasons.append(row["reason"])
            ok, detail = RE.validate_reason(row["reason"], ev)
            if not ok:
                validation_failures.append({"user_id": uid, "item_id": row["item_id"], "detail": detail})
            if kind == "itemknn_contributions":
                j = int(row["item_id"][1:]) - 1
                contributions = R[i] * S_eff[:, j]
                authoritative_score = float(main_app.ENGINE["S"][i, j])
                # 分数以模型对外返回的 S 为准；贡献求和与其差仅可能来自 float32 的末位舍入。
                if (row["score"] != round(authoritative_score, 4)
                        or ev["total_score"] != round(authoritative_score, 4)
                        or abs(float(contributions.sum()) - authoritative_score) > 0.0001):
                    contribution_mismatches.append({"user_id": uid, "item_id": row["item_id"], "field": "total_score"})
                if int((R[i] > 0).sum()) != ev["user_history_count"] or int((contributions > 0).sum()) != ev["positive_contributor_count"]:
                    contribution_mismatches.append({"user_id": uid, "item_id": row["item_id"], "field": "counts"})
                for c in ev["contributors"]:
                    contributor_rows += 1
                    k = int(c["item_id"][1:]) - 1
                    expected_sim = float(S_eff[k, j])
                    expected_contrib = float(R[i, k] * S_eff[k, j])
                    if R[i, k] <= 0 or k == j or items[k]["title"] != c["title"] or items[k]["category"] != c["category"]:
                        evidence_mismatches.append({"user_id": uid, "item_id": row["item_id"], "source": c["item_id"], "detail": "not a real history interaction"})
                    if abs(c["similarity"] - expected_sim) > 0.00005 or abs(c["contribution"] - expected_contrib) > 0.00005:
                        contribution_mismatches.append({"user_id": uid, "item_id": row["item_id"], "field": "contributor", "source": c["item_id"]})
                    if c["title"] not in row["reason"] or f"{c['similarity']:.4f}" not in row["reason"] or f"{c['contribution']:.4f}" not in row["reason"]:
                        evidence_mismatches.append({"user_id": uid, "item_id": row["item_id"], "source": c["item_id"], "detail": "reason text missing contributor anchor"})
                if abs(sum(c["contribution"] for c in ev["contributors"]) + ev["other_positive_contribution"] - ev["total_score"]) > 0.0002:
                    contribution_mismatches.append({"user_id": uid, "item_id": row["item_id"], "field": "decomposition_sum"})
                warm_top_shares.append(float(ev["top_contributors_share"]))
                if row["reason"] != RE.compose_reason(row["title"], ev):
                    evidence_mismatches.append({"user_id": uid, "item_id": row["item_id"], "detail": "deterministic mock reason mismatch"})
            elif kind == "cold_start_exploration":
                j = int(row["item_id"][1:]) - 1
                if ev["user_history_count"] != 0 or ev["contributors"] != [] or row["score"] != 0.0 or ev["item_interaction_count"] != int((R[:, j] > 0).sum()):
                    evidence_mismatches.append({"user_id": uid, "item_id": row["item_id"], "detail": "cold-start evidence mismatch"})

            if uid not in examples and rank == 1:
                examples[uid] = {"item_id": row["item_id"], "title": row["title"], "score": row["score"], "reason": row["reason"], "reason_evidence": ev}

    total = int(sum(type_counts.values()))
    passed = total - len(validation_failures)
    summary = {
        "recommendations_checked": total,
        "users_total": len(user_ids),
        "users_with_recommendations": len(user_ids) - len(empty_users),
        "empty_recommendation_users": empty_users,
        "reason_anchor_pass": passed,
        "reason_anchor_fail": len(validation_failures),
        "reason_anchor_pass_rate": round(passed / total, 4) if total else 0.0,
        "unique_reasons": len(set(reasons)),
        "rows_by_evidence_type": dict(sorted(type_counts.items())),
        "personalized_contributor_rows_checked": contributor_rows,
        "contribution_value_mismatches": len(contribution_mismatches),
        "history_or_anchor_mismatches": len(evidence_mismatches),
        "mean_top3_contribution_share": round(float(np.mean(warm_top_shares)), 4) if warm_top_shares else 0.0,
        "max_top3_contribution_share": round(float(np.max(warm_top_shares)), 4) if warm_top_shares else 0.0,
    }
    checks = {
        "all_reasons_pass_anchor_validation": len(validation_failures) == 0,
        "all_contributions_are_actual_history_items": len(evidence_mismatches) == 0,
        "all_similarity_and_contribution_values_recomputed": len(contribution_mismatches) == 0,
        "cold_start_is_marked_as_nonpersonalized_exploration": type_counts.get("cold_start_exploration", 0) > 0,
    }
    payload = {
        "meta": {
            "command": "python scripts/check_explainability.py",
            "seed": 20260101,
            "k": K,
            "llm_backend": main_app.ENGINE["llm"].backend,
            "model": "ItemKNN(topk=30) + local grounded explanation (mock backend)",
            "formula": "score(i,j) = sum_k R[i,k] * S_eff[k,j]; evidence reports top-3 positive contributions",
        },
        "summary": summary,
        "checks": checks,
        "examples": {"u0020": examples.get("u0020"), "u0320": examples.get("u0320")},
        "failures": {
            "validation": validation_failures[:20],
            "evidence": evidence_mismatches[:20],
            "contribution": contribution_mismatches[:20],
        },
    }
    json_path = os.path.join(OUT_DIR, "explainability_check.json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    warm_example = examples.get("u0020")
    cold_example = examples.get("u0320")
    md = [
        "# 推荐理由可核验性检查报告", "",
        f"- 复现命令：`python scripts/check_explainability.py`（离线 `mock`，数据种子 20260101，Top-{K}）。",
        "- 评分与贡献分解：`score(i,j) = Σ_k R[i,k] × S_eff[k,j]`；`S_eff` 为与 ItemKNN(topk=30) 打分的 top-k 截断矩阵一致的相似度矩阵。",
        "- 对每条 `itemknn_contributions` 推荐，脚本独立重算历史交互数、正贡献邻居数、总分、top-3 来源物品的相似度与贡献，并检查理由文本包含全部证据锚点。", "",
        "## 1. 汇总结果", "",
        "| 指标 | 结果 |", "|---|---:|",
        f"| 检查用户数 | {summary['users_total']} |",
        f"| 产生推荐的用户数 | {summary['users_with_recommendations']} |",
        f"| 检查推荐条目数 | {summary['recommendations_checked']} |",
        f"| 理由锚点校验通过 | {summary['reason_anchor_pass']}/{summary['recommendations_checked']}（{summary['reason_anchor_pass_rate']:.2%}） |",
        f"| 不同理由文本数 | {summary['unique_reasons']}/{summary['recommendations_checked']} |",
        f"| 个性化推荐检查的贡献项数 | {summary['personalized_contributor_rows_checked']} |",
        f"| 贡献数值重算不一致数 | {summary['contribution_value_mismatches']} |",
        f"| 历史来源或文本锚点不一致数 | {summary['history_or_anchor_mismatches']} |",
        f"| top-3 贡献占比均值 | {summary['mean_top3_contribution_share']:.2%} |",
        f"| top-3 贡献占比最大值 | {summary['max_top3_contribution_share']:.2%} |", "",
        "## 2. 按证据类型统计", "",
        "| 证据类型 | 条目数 | 含义 |", "|---|---:|---|",
        f"| itemknn_contributions | {type_counts.get('itemknn_contributions', 0)} | 有历史交互且存在正相似度贡献，理由引用贡献最高的前 3 条历史内容及精确数值 |",
        f"| cold_start_exploration | {type_counts.get('cold_start_exploration', 0)} | 无历史交互，明确标注为默认顺序探索，并给出可核验的全站交互热度，不声称个性化 |",
        f"| no_positive_similarity_evidence | {type_counts.get('no_positive_similarity_evidence', 0)} | 有历史交互但本内容无正贡献，明确标注缺少个性化依据 |", "",
        "## 3. 实际样例：u0020 的首条推荐", "",
    ]
    if warm_example:
        md += [f"- 推荐内容：`{warm_example['item_id']}`《{warm_example['title']}》，推荐分数 `{warm_example['score']:.4f}`。",
               f"- 推荐理由：{warm_example['reason']}", "",
               "| 历史来源物品 | 类目 | 相似度 | 对本推荐的贡献 | 占本推荐总分 |", "|---|---|---:|---:|---:|"]
        for c in warm_example["reason_evidence"]["contributors"]:
            md.append(f"| `{c['item_id']}`《{c['title']}》 | {c['category']} | {c['similarity']:.4f} | {c['contribution']:.4f} | {c['share']:.2%} |")
        ev = warm_example["reason_evidence"]
        md += ["", f"- 核对：该用户历史交互 {ev['user_history_count']} 条，其中 {ev['positive_contributor_count']} 条产生正贡献；"
                   f"上述前 3 项贡献合计占总分 {ev['top_contributors_share']:.2%}，其余正贡献合计 {ev['other_positive_contribution']:.4f} 分。"
                   "相似度与贡献值来自模型内部 top-k 截断矩阵及真实 0/1 交互，不依赖大模型自由生成。", ""]
    md += ["## 4. 冷启动样例：u0320 的首条推荐", ""]
    if cold_example:
        ev = cold_example["reason_evidence"]
        md += [f"- 推荐内容：`{cold_example['item_id']}`《{cold_example['title']}》，推荐分数 `{cold_example['score']:.4f}`。",
               f"- 推荐理由：{cold_example['reason']}", "",
               f"- 核对：该用户历史交互数为 {ev['user_history_count']}，`contributors=[]`，证据类型为 `{ev['type']}`，未伪造个性化相似度；全站热度 {ev['item_interaction_count']} 次可由交互矩阵列求和核对。", ""]
    md += ["## 5. 结论与边界", "",
           f"- `mock` 后端下 {passed}/{total} 条推荐理由通过证据锚点校验，贡献数值与真实历史来源不一致数为 {len(evidence_mismatches) + len(contribution_mismatches)}。",
           "- 有交互用户的理由逐条引用其真实历史内容、相似度、贡献分与合计分，因此可回到 `R` 与 ItemKNN 矩阵逐项复核。",
           "- 理由只列贡献最高的前 3 条历史来源，不代表全部贡献；其合计占比见上表，不应把单个 top 来源误称为推荐的全部原因。",
           "- 无历史交互用户不生成虚假的个性化理由，而是诚实说明默认顺序探索及全站热度参考；真正个性化冷启动推荐仍属于可选改进方向。",
           "- 若后端为真实大模型，`explain` 仅在输出包含全部证据锚点时接受，否则回退为同一确定性证据表述；离线数字均来自 `mock` 规则。", ""]
    md_path = os.path.join(OUT_DIR, "explainability_check.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md).rstrip() + "\n")
    print("explainability_check ->", json_path, "/", md_path)
    print("summary:", json.dumps(summary, ensure_ascii=False))
    if not all(checks.values()):
        raise SystemExit("explainability check failed: " + json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
