#!/usr/bin/env python3
"""K-Means 簇数 k 网格搜索(第 6-8 天实验, ML 侧)。

用法:
    python scripts/exp_kmeans.py

数据预处理与 ml/train.py:run_cluster 一致: 行归一化交互矩阵。结果写入:
    reports/exp_kmeans.json
    reports/exp_kmeans.md
"""
import argparse
import json
import os
import sys
import time

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "ml"))
import data as D  # noqa: E402
import cluster as CL  # noqa: E402

K_GRID = list(range(2, 9))
PRIMARY_SEED = 42
STABILITY_SEEDS = [42, 43, 44]
ELBOW_MAX_DROP = 0.03


def _elbow_k(grid, max_drop=ELBOW_MAX_DROP):
    """拐点启发式: 首个 k>=3 且相邻 k 相对 inertia 降幅 < max_drop 的 k。"""
    for i in range(1, len(grid)):
        prev, cur = grid[i - 1], grid[i]
        if cur["k"] < 3:
            continue
        drop = ((prev["inertia"] - cur["inertia"]) / prev["inertia"]
                if prev["inertia"] else 0.0)
        if drop < max_drop:
            return cur["k"]
    return grid[-1]["k"]

def save_curve(results, best, rec, out_path):
    """绘制 silhouette / inertia 随 k 变化双子图并保存 PNG(不参与任何计算)。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("缺少 matplotlib, 无法保存曲线图; 请先: pip install matplotlib") from exc

    ks = [r["k"] for r in results]
    sils = [r["silhouette"] for r in results]
    iners = [r["inertia"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(ks, sils, marker="o", linewidth=1.8, color="#1f77b4",
             label=f"silhouette (seed={PRIMARY_SEED})")
    ax1.scatter([best["k"]], [best["silhouette"]], marker="*", s=180,
                color="#d62728", zorder=5, label=f"best k={best['k']}")
    ax1.scatter([rec["k"]], [rec["silhouette"]], marker="D", s=70,
                color="#2ca02c", zorder=5, label=f"recommended k={rec['k']}")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Silhouette")
    ax1.set_title("K-Means: Silhouette vs k")
    ax1.set_xticks(ks)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(ks, iners, marker="o", linewidth=1.8, color="#ff7f0e",
             label=f"inertia (seed={PRIMARY_SEED})")
    ax2.scatter([rec["k"]], [rec["inertia"]], marker="D", s=70,
                color="#2ca02c", zorder=5, label=f"recommended k={rec['k']}")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Inertia")
    ax2.set_title("K-Means: Inertia vs k (elbow)")
    ax2.set_xticks(ks)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def run(data_dir, out_dir):
    d = D.load_all(data_dir)
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)

    results = []
    for k in K_GRID:
        runs = []
        for seed in STABILITY_SEEDS:
            t0 = time.perf_counter()
            labels, _, inertia = CL.kmeans(X, k, seed)
            sil = CL.silhouette(X, labels)
            sec = time.perf_counter() - t0
            runs.append({"seed": seed, "silhouette": float(sil),
                         "inertia": float(inertia), "sec": sec,
                         "sizes": [int((labels == c).sum()) for c in range(k)]})
        primary = runs[0]
        sils = [r["silhouette"] for r in runs]
        iners = [r["inertia"] for r in runs]
        results.append({
            "k": k,
            "silhouette": round(primary["silhouette"], 4),
            "inertia": round(primary["inertia"], 1),
            "sec": round(primary["sec"], 2),
            "silhouette_mean": round(float(np.mean(sils)), 4),
            "silhouette_std": round(float(np.std(sils)), 4),
            "inertia_mean": round(float(np.mean(iners)), 1),
            "inertia_std": round(float(np.std(iners)), 1),
            "cluster_sizes": primary["sizes"],
            "runs": [{"seed": r["seed"], "silhouette": round(r["silhouette"], 4),
                      "inertia": round(r["inertia"], 1)} for r in runs],
        })

    best = max(results, key=lambda r: (r["silhouette"], -r["k"]))
    rec_k = _elbow_k(results)
    rec = next(r for r in results if r["k"] == rec_k)

    payload = {
        "experiment": "kmeans_k_grid",
        "data": {
            "data_dir": os.path.relpath(data_dir, BASE_DIR), "n_users": len(d["users"]),
            "n_items": len(d["items"]),
            "preprocess": "R / (||R_row|| + 1e-9)",
            "k_candidates": K_GRID, "primary_seed": PRIMARY_SEED,
            "stability_seeds": STABILITY_SEEDS,
        },
        "results": results,
        "best": {"criterion": "max silhouette (seed=42)", "k": best["k"],
                 "silhouette": best["silhouette"], "inertia": best["inertia"]},
        "recommended": {
            "k": rec["k"], "silhouette": rec["silhouette"],
            "inertia": rec["inertia"],
            "rule": (f"elbow: 相邻 k 的 inertia 相对降幅首次 < {ELBOW_MAX_DROP} 的最小 k>=3; "
                     "并参考用户 group_id=4 组的业务解释"),
        },
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exp_kmeans.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["# K-Means 簇数 k 网格搜索", "",
             f"- 数据: {len(d['users'])} 用户 × {len(d['items'])} 内容, 特征为行归一化交互矩阵",
             f"- 候选 k: {K_GRID}; 主结果 seed={PRIMARY_SEED}; 稳定性 seed={STABILITY_SEEDS}",
             "", "## 对比表", "",
             "| k | silhouette | inertia | silhouette 均值 | silhouette 标准差 | inertia 均值 | 簇规模(seed=42) | 耗时(s) | 最高轮廓系数组 | 推荐选择组 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        sizes = ",".join(str(x) for x in r["cluster_sizes"])
        lines.append("| {} | {} | {} | {} | {} | {} | [{}] | {} | {} | {} |".format(
            r["k"], r["silhouette"], r["inertia"],
            r["silhouette_mean"], r["silhouette_std"],
            r["inertia_mean"], sizes, r["sec"],
            "是" if r is best else "", "是" if r is rec else ""))
    lines += ["",
              f"- 最高轮廓系数组: k = {best['k']} "
              f"(silhouette={best['silhouette']}, inertia={best['inertia']})",
              f"- 推荐选择组: k = {rec['k']} "
              f"(silhouette={rec['silhouette']}, inertia={rec['inertia']})",
              f"- 推荐依据: {payload['recommended']['rule']}",
              "", "## 曲线数据 (silhouette / inertia 随 k 变化)", "",
              "| k | silhouette | inertia | inertia 环比降幅 |",
              "|---|---|---|---|"]
    prev = None
    for r in results:
        drop = ("-" if prev is None else
                f"{(prev['inertia'] - r['inertia']) / prev['inertia']:.2%}")
        lines.append(f"| {r['k']} | {r['silhouette']} | {r['inertia']} | {drop} |")
        prev = r
    lines.append("")
    with open(os.path.join(out_dir, "exp_kmeans.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    save_curve(results, best, rec, os.path.join(out_dir, "exp_kmeans_curve.png"))

    print(f"exp_kmeans: best k={best['k']} (silhouette={best['silhouette']}), "
          f"recommended k={rec['k']}; -> {out_dir}")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(BASE_DIR, "data"))
    ap.add_argument("--out-dir", default=os.path.join(BASE_DIR, "reports"))
    args = ap.parse_args()
    run(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
