#!/usr/bin/env python3
"""根据 exp_logreg.json 与 exp_kmeans.json 生成 reports/exp_summary.md 结论草稿。

用法:
    python scripts/exp_summary.py
    (需要先运行 scripts/exp_logreg.py 与 scripts/exp_kmeans.py)
"""
import argparse
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run(out_dir):
    lr = _load(os.path.join(out_dir, "exp_logreg.json"))
    km = _load(os.path.join(out_dir, "exp_kmeans.json"))
    lr_results = {r["l2"]: r for r in lr["results"]}
    km_results = {r["k"]: r for r in km["results"]}
    lr_sorted = sorted(lr["results"], key=lambda r: r["l2"])
    km_sorted = sorted(km["results"], key=lambda r: r["k"])

    b_l2, r_l2 = lr["best"]["l2"], lr["recommended"]["l2"]
    b_k, r_k = km["best"]["k"], km["recommended"]["k"]

    rec_curve = lr["curves"][str(r_l2)]
    f1_best_ep = rec_curve["epoch"][rec_curve["test_macro_f1"].index(
        max(rec_curve["test_macro_f1"]))]
    loss_min, loss_max = min(rec_curve["loss"]), max(rec_curve["loss"])
    f1_min, f1_max = min(rec_curve["test_macro_f1"]), max(rec_curve["test_macro_f1"])

    # K-Means: 拐点附近的 inertia 环比降幅
    drops = []
    for i in range(1, len(km_sorted)):
        prev, cur = km_sorted[i - 1], km_sorted[i]
        d = (prev["inertia"] - cur["inertia"]) / prev["inertia"] if prev["inertia"] else 0.0
        drops.append((cur["k"], d))

    lines = [
        "# 第 6-8 天超参数实验结论草稿（ML 侧）",
        "",
        "> 数据来源：`reports/exp_logreg.json`、`reports/exp_kmeans.json`；"
        "本文件由 `scripts/exp_summary.py` 自动生成，数字与 JSON 一致。",
        "",
        "## 1. 结论速览",
        "",
        "| 实验 | 最高指标组 | 推荐选择组 | 说明 |",
        "|---|---|---|---|",
        f"| 逻辑回归 L2 网格 | L2={b_l2}（macro_f1={lr['best']['macro_f1']}，"
        f"accuracy={lr['best']['accuracy']}） | L2={r_l2} | "
        "推荐规则：4 个随机划分的 macro_f1 均值最高；与最高均值差 <= 0.005 时取更大 l2 |",
        f"| K-Means k 网格 | k={b_k}（silhouette={km['best']['silhouette']}） | "
        f"k={r_k}（silhouette={km_results[r_k]['silhouette']}） | "
        "最高轮廓系数与业务可解释性需要折中 |",
        "",
        "## 2. 逻辑回归 L2 网格",
        "",
        "| L2 | 主划分 Accuracy | 主划分 Macro-F1 | 多划分 Macro-F1 均值 | 多划分 Macro-F1 标准差 |",
        "|---|---|---|---|---|",
    ]
    for r in lr_sorted:
        lines.append(
            f"| {r['l2']} | {r['accuracy']} | {r['macro_f1']} | "
            f"{r['stability']['macro_f1_mean']} | {r['stability']['macro_f1_std']} |")
    lines += [
        "",
        f"- 主划分（seed={lr['data']['split_seed']}）下最高指标组为 "
        f"L2={b_l2}（accuracy={lr['best']['accuracy']}，macro_f1={lr['best']['macro_f1']}）。",
        f"- 正则过强时明显欠拟合：L2=0.1 时 macro_f1={lr_results[0.1]['macro_f1']}，"
        f"L2=1.0 时 {lr_results[1.0]['macro_f1']}，L2=10.0 时 "
        f"{lr_results[10.0]['macro_f1']}（接近每类均分）。",
        f"- 多划分稳定性：L2=0.01 的 macro_f1 均值最高 "
        f"({lr_results[0.01]['stability']['macro_f1_mean']}，标准差 "
        f"{lr_results[0.01]['stability']['macro_f1_std']})；L2=0.001 的主划分指标为 "
        f"{lr_results[0.001]['macro_f1']}，但多划分标准差达 "
        f"{lr_results[0.001]['stability']['macro_f1_std']}，对划分很敏感；"
        f"L2=0.0001 更稳（标准差 {lr_results[0.0001]['stability']['macro_f1_std']}）"
        f"但均值较低（{lr_results[0.0001]['stability']['macro_f1_mean']}）。",
        f"- 训练曲线：推荐组（L2={r_l2}）的 loss 在 {loss_min} ~ {loss_max} 之间振荡，"
        f"test macro_f1 在 {f1_min} ~ {f1_max} 之间波动，最好值出现在第 {f1_best_ep} epoch。"
        "曲线不单调的原因是原模型权重梯度 `X.T @ err` 未按样本数平均，"
        "与平均交叉熵 loss 口径不一致，在 lr=0.5 下步长偏大（本实验未改模型代码）。",
        "",
        "## 3. K-Means k 网格",
        "",
        "| k | silhouette | inertia | silhouette 均值 | silhouette 标准差 | 簇规模(seed=42) |",
        "|---|---|---|---|---|---|",
    ]
    for r in km_sorted:
        sizes = ",".join(str(x) for x in r["cluster_sizes"])
        lines.append(
            f"| {r['k']} | {r['silhouette']} | {r['inertia']} | "
            f"{r['silhouette_mean']} | {r['silhouette_std']} | [{sizes}] |")
    drop_text = "、".join(f"k={k} 环比 {d:.2%}" for k, d in drops)
    lines += [
        "",
        f"- 最高轮廓系数组为 k={b_k}（silhouette={km['best']['silhouette']}），"
        "但绝对水平低于 0.2，说明用户行为簇结构本身较弱。",
        f"- inertia 的相对降幅：{drop_text}。从 k={r_k} 起边际下降首次低于 3%，"
        f"出现拐点，继续增大 k 收益有限。",
        f"- 推荐选择 k={r_k}（silhouette={km_results[r_k]['silhouette']}，"
        f"inertia={km_results[r_k]['inertia']}）："
        "① 处于 inertia 拐点附近；② 与数据生成中的 4 个 group_id 分组（4 类兴趣偏好群）一致，"
        "便于业务解释和分群运营；k=2 虽然轮廓系数更高，但只能给出两个粗粒度群体。",
        f"- 稳定性：k=2 在 3 个随机种子下的 silhouette 标准差为 "
        f"{km_results[2]['silhouette_std']}，k={r_k} 为 {km_results[r_k]['silhouette_std']}，"
        f"k=6 最大（{km_results[6]['silhouette_std']}），说明较大 k 对初始化更敏感。",
        "",
        "## 4. 为什么最终选择的参数不一定是指标最高的那组",
        "",
        "超参数选择通常不是简单取单次实验指标最高的那一组，而是多目标权衡：",
        "",
        f"1. **稳定性**：单次划分或单次随机初始化下的最高分可能来自偶然。"
        f"逻辑回归 L2=0.001 在主划分上 macro_f1={lr_results[0.001]['macro_f1']}，"
        f"但 4 个划分的均值仅 {lr_results[0.001]['stability']['macro_f1_mean']}、"
        f"标准差 {lr_results[0.001]['stability']['macro_f1_std']}；"
        f"K-Means k=6 的 silhouette 标准差达 {km_results[6]['silhouette_std']}。"
        "跨种子/跨划分都稳定的参数更值得选。",
        f"2. **过拟合与泛化**：正则越弱（L2 越小）越容易拟合训练集，但泛化可能变差。"
        f"本实验中 L2 从 0.01 降到 0.0001 后，多划分 macro_f1 均值从 "
        f"{lr_results[0.01]['stability']['macro_f1_mean']} 降到 "
        f"{lr_results[0.0001]['stability']['macro_f1_mean']}，"
        "说明过弱的正则没有带来更好的泛化。",
        f"3. **可解释性与业务可用性**：K-Means 的最高轮廓系数 k={b_k} 只能分成两群，"
        f"而 k={r_k} 与数据中的 4 个 group_id 分组吻合，更适合报告与运营落地；"
        f"因此即使 silhouette 略低，也优先推荐 k={r_k}。",
        f"4. **计算成本**：K-Means 的复杂度随 k 增大而增加；本次数据量小，实测耗时 "
        f"k=2: {km_results[2]['sec']}s、k=8: {km_results[8]['sec']}s，差异不明显，"
        "但参数选择仍需受部署与训练成本约束。",
        "",
        f"因此，最高指标组是结论的起点和上限参考；最终推荐组要结合多划分稳定性、泛化差距、"
        f"可解释性和成本共同决定。本次逻辑回归的最高指标组（L2={b_l2}）与推荐组"
        f"（L2={r_l2}）恰好重合，而 K-Means 出现分化：最高轮廓系数 k={b_k}、推荐 k={r_k}，"
        "正说明“最高指标”不是唯一的推荐依据。",
        "",
        "## 5. 局限与后续",
        "",
        "- 逻辑回归的 loss/F1 振荡来自原实现的梯度口径（权重梯度未除以样本数）与 lr=0.5；"
        "后续若允许修改模型实现，建议做梯度归一化或降低 lr 的对照实验后再确认 L2 结论。",
        "- 本次结论基于小样本（900 条文本、320 个用户）与固定种子，"
        "指标差异可能部分落在噪声范围内。",
        "- 本实验只读写 ml/、data/、reports/，未改动 app/ 与 llm_client.py；"
        "脚本仅依赖 numpy 与 Python 标准库。",
        "",
    ]

    path = os.path.join(out_dir, "exp_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"exp_summary -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(BASE_DIR, "reports"))
    args = ap.parse_args()
    run(args.out_dir)


if __name__ == "__main__":
    main()