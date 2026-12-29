#!/usr/bin/env python3
"""逻辑回归 L2 正则系数网格搜索(第 6-8 天实验, ML 侧)。

用法:
    python scripts/exp_logreg.py

只读 data/, 不修改 ml/supervised.py; 结果写入:
    reports/exp_logreg.json
    reports/exp_logreg.md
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
import supervised as SV  # noqa: E402

L2_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
LR = 0.5
EPOCHS = 400
TEST_RATIO = 0.25
SPLIT_SEED = 7
STABILITY_SEEDS = [7, 42, 123, 2026]
TIMING_REPEATS = 3
EVAL_EVERY = 10
NEAR_TIE = 0.005


def metrics(y, p):
    """与 ml/train.py:metrics 口径一致。"""
    acc = float((y == p).mean())
    f1s = []
    for c in set(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4)}


def fit_with_history(l2, Xtr, ytr, Xte, yte, lr=LR, epochs=EPOCHS, eval_every=EVAL_EVERY):
    """按 ml/supervised.py:30-42 的更新复现训练, 额外记录采样 epoch 的 loss/F1。

    原模型类不做修改; 训练完成后会与 LogisticRegression.fit 的结果做一致性校验。
    """
    n, d = Xtr.shape
    n_cls = int(ytr.max()) + 1
    w = np.zeros((d, n_cls))
    b = np.zeros(n_cls)
    Y = SV._onehot(ytr, n_cls)
    curve = {"epoch": [], "loss": [], "train_macro_f1": [], "test_macro_f1": [],
             "test_accuracy": []}
    for ep in range(1, epochs + 1):
        P = SV._softmax(Xtr @ w + b)
        err = P - Y
        w -= lr * (Xtr.T @ err + l2 * w)
        b -= lr * err.mean(axis=0)
        if ep == 1 or ep % eval_every == 0 or ep == epochs:
            logits = Xtr @ w + b
            P2 = SV._softmax(logits)
            ce = -np.log(P2[np.arange(n), ytr] + 1e-12).mean()
            with np.errstate(over="ignore", invalid="ignore"):
                penalty = 0.5 * l2 * float((w ** 2).sum())
            loss = float(ce + penalty)
            if not np.isfinite(loss):
                loss = None  # 极端参数下发散, JSON 中记为 null, 避免写出非标准 Infinity
            ptr = logits.argmax(axis=1)
            pte = (Xte @ w + b).argmax(axis=1)
            curve["epoch"].append(ep)
            curve["loss"].append(round(loss, 4) if loss is not None else None)
            curve["train_macro_f1"].append(metrics(ytr, ptr)["macro_f1"])
            curve["test_macro_f1"].append(metrics(yte, pte)["macro_f1"])
            curve["test_accuracy"].append(metrics(yte, pte)["accuracy"])
    return w, b, n_cls, curve


def save_curve(results, curves, best, rec, out_dir):
    """绘制 L2 指标对比与收敛曲线(2x2)并保存 PNG(只读已算好的结果, 不参与计算)。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("缺少 matplotlib, 无法保存曲线图; 请先: pip install matplotlib") from exc

    l2s = [r["l2"] for r in results]
    x = np.arange(len(l2s))
    xticklabels = [f"{v:g}" for v in l2s]
    accs = [r["accuracy"] for r in results]
    f1s = [r["macro_f1"] for r in results]
    stab_f1 = [r["stability"]["macro_f1_mean"] for r in results]
    stab_f1_std = [r["stability"]["macro_f1_std"] for r in results]
    stab_acc = [r["stability"]["accuracy_mean"] for r in results]
    stab_acc_std = [r["stability"]["accuracy_std"] for r in results]
    rec_idx = l2s.index(rec["l2"])
    best_idx = l2s.index(best["l2"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ax = axes[0][0]
    ax.plot(x, accs, marker="o", label="Accuracy (main split, seed=7)", color="#1f77b4")
    ax.plot(x, f1s, marker="s", label="Macro-F1 (main split, seed=7)", color="#d62728")
    ax.axvline(rec_idx, color="#2ca02c", linestyle="--", linewidth=1.0)
    ax.annotate(f"recommended L2={rec['l2']:g}",
                xy=(rec_idx, f1s[rec_idx]), xytext=(8, 12),
                textcoords="offset points", fontsize=8, color="#2ca02c")
    if best_idx != rec_idx:
        ax.axvline(best_idx, color="#7f7f7f", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels)
    ax.set_xlabel("L2")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Logistic Regression: metric vs L2 (main split)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[0][1]
    ax.errorbar(x, stab_f1, yerr=stab_f1_std, marker="o", capsize=4,
                color="#d62728", label="Macro-F1 mean ± std over 4 splits")
    ax.errorbar(x, stab_acc, yerr=stab_acc_std, marker="s", capsize=4,
                color="#1f77b4", label="Accuracy mean ± std over 4 splits")
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels)
    ax.set_xlabel("L2")
    ax.set_ylabel("Score")
    ax.set_title("L2 stability across 4 splits")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    curve = curves[str(rec["l2"])]
    epochs = curve["epoch"]
    ax = axes[1][0]
    pts = [(e, v) for e, v in zip(epochs, curve["loss"]) if v is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#ff7f0e", linewidth=1.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("Loss (cross-entropy + L2 penalty)")
    ax.set_title(f"Training loss vs epoch (recommended L2={rec['l2']:g})")
    ax.grid(True, alpha=0.3)

    ax = axes[1][1]
    ax.plot(epochs, curve["train_macro_f1"], color="#1f77b4", label="train Macro-F1")
    ax.plot(epochs, curve["test_macro_f1"], color="#d62728", label="test Macro-F1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Macro-F1 vs epoch (recommended L2={rec['l2']:g})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_logreg_curve.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

def run(data_dir, out_dir):
    d = D.load_all(data_dir)
    X, y, _, labels = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), TEST_RATIO, seed=SPLIT_SEED)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    # 预热, 避免首次 BLAS 调用拉高第一组耗时
    SV.LogisticRegression(lr=LR, epochs=10, l2=0.01).fit(Xtr, ytr)

    results = []
    curves = {}
    for l2 in L2_GRID:
        times = []
        m = None
        for _ in range(TIMING_REPEATS):
            t0 = time.perf_counter()
            m = SV.LogisticRegression(lr=LR, epochs=EPOCHS, l2=l2).fit(Xtr, ytr)
            times.append(time.perf_counter() - t0)
        mt = metrics(yte, m.predict(Xte))

        seeds_metrics = []
        for seed in STABILITY_SEEDS:
            tr_s, te_s = D.train_test_split(list(range(len(y))), TEST_RATIO, seed=seed)
            ms = SV.LogisticRegression(lr=LR, epochs=EPOCHS, l2=l2).fit(X[tr_s], y[tr_s])
            seeds_metrics.append(metrics(y[te_s], ms.predict(X[te_s])))
        f1_vals = [x["macro_f1"] for x in seeds_metrics]
        acc_vals = [x["accuracy"] for x in seeds_metrics]

        w, b, _, curve = fit_with_history(l2, Xtr, ytr, Xte, yte)
        p_hist = (Xte @ w + b).argmax(axis=1)
        if not np.array_equal(p_hist, m.predict(Xte)):
            raise RuntimeError(f"history 训练与 LogisticRegression.fit 不一致 (l2={l2})")
        curves[str(l2)] = curve

        results.append({
            "l2": l2,
            "accuracy": mt["accuracy"],
            "macro_f1": mt["macro_f1"],
            "sec": round(float(np.mean(times)), 4),
            "sec_runs": [round(t, 4) for t in times],
            "stability": {
                "seeds": STABILITY_SEEDS,
                "macro_f1_mean": round(float(np.mean(f1_vals)), 4),
                "macro_f1_std": round(float(np.std(f1_vals)), 4),
                "accuracy_mean": round(float(np.mean(acc_vals)), 4),
                "accuracy_std": round(float(np.std(acc_vals)), 4),
                "per_seed": [{"seed": s, **mm}
                             for s, mm in zip(STABILITY_SEEDS, seeds_metrics)],
            },
        })

    best = max(results, key=lambda r: (r["macro_f1"], r["accuracy"]))
    max_mean = max(r["stability"]["macro_f1_mean"] for r in results)
    near = [r for r in results if r["stability"]["macro_f1_mean"] >= max_mean - NEAR_TIE]
    rec = max(near, key=lambda r: (r["stability"]["macro_f1_mean"], r["l2"]))

    payload = {
        "experiment": "logreg_l2_grid",
        "data": {
            "data_dir": os.path.relpath(data_dir, BASE_DIR),
            "n_samples": len(y), "n_features": int(X.shape[1]),
            "n_train": len(tr), "n_test": len(te),
            "test_ratio": TEST_RATIO, "split_seed": SPLIT_SEED,
            "labels": labels,
            "fixed": {"lr": LR, "epochs": EPOCHS},
            "l2_candidates": L2_GRID,
            "timing_repeats": TIMING_REPEATS,
            "stability_seeds": STABILITY_SEEDS,
            "curve_eval_every": EVAL_EVERY,
        },
        "results": results,
        "best": {"criterion": "macro_f1 (split seed 7)",
                 "l2": best["l2"], "accuracy": best["accuracy"],
                 "macro_f1": best["macro_f1"]},
        "recommended": {
            "l2": rec["l2"],
            "rule": "多划分平均 macro_f1 最高; 与最高均值差 <= 0.005 时取更大 l2",
            "macro_f1_mean": rec["stability"]["macro_f1_mean"],
            "macro_f1_std": rec["stability"]["macro_f1_std"],
        },
        "curves": curves,
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exp_logreg.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["# 逻辑回归 L2 正则网格搜索", "",
             f"- 数据: {len(y)} 条文本, {int(X.shape[1])} 维字符特征, 标签 {labels}",
             f"- 划分: 训练 {len(tr)} / 测试 {len(te)} (test_ratio={TEST_RATIO}, seed={SPLIT_SEED})",
             f"- 固定: lr={LR}, epochs={EPOCHS}; 候选 L2: {L2_GRID}",
             f"- 耗时: 每组重复 {TIMING_REPEATS} 次取平均; 稳定性: 划分种子 {STABILITY_SEEDS}",
             "", "## 对比表", "",
             "| L2 | Accuracy | Macro-F1 | 多划分 F1 均值 | 多划分 F1 标准差 | 耗时(s) | 最高指标组 | 推荐选择组 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["l2"], r["accuracy"], r["macro_f1"],
            r["stability"]["macro_f1_mean"], r["stability"]["macro_f1_std"],
            r["sec"],
            "是" if r is best else "",
            "是" if r is rec else ""))
    lines += ["",
              f"- 最高指标组 (按主划分 macro_f1): L2 = {best['l2']} "
              f"(accuracy={best['accuracy']}, macro_f1={best['macro_f1']})",
              f"- 推荐选择组: L2 = {rec['l2']} "
              f"(多划分 macro_f1 均值 {rec['stability']['macro_f1_mean']}, "
              f"标准差 {rec['stability']['macro_f1_std']})",
              "",
              "## 曲线数据 (推荐组, 每 {} epoch 采样; 完整数据见 JSON)".format(EVAL_EVERY),
              "",
              "| epoch | loss | train_macro_f1 | test_macro_f1 | test_accuracy |",
              "|---|---|---|---|---|"]
    rec_curve = curves[str(rec["l2"])]
    for i in range(len(rec_curve["epoch"])):
        lines.append("| {} | {} | {} | {} | {} |".format(
            rec_curve["epoch"][i], rec_curve["loss"][i],
            rec_curve["train_macro_f1"][i], rec_curve["test_macro_f1"][i],
            rec_curve["test_accuracy"][i]))
    lines += ["",
              "注: 原模型 w 的梯度为 X.T @ err（未除以样本数），与 loss 中的平均交叉熵口径不一致，"
              "在 lr=0.5 下 loss/F1 曲线存在明显振荡；本实验未修改模型代码，结论仅针对当前实现。",
              ""]
    with open(os.path.join(out_dir, "exp_logreg.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    save_curve(results, curves, best, rec, out_dir)
    print(f"exp_logreg: best L2={best['l2']} (macro_f1={best['macro_f1']}), "
          f"recommended L2={rec['l2']}; -> {out_dir}")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(BASE_DIR, "data"))
    ap.add_argument("--out-dir", default=os.path.join(BASE_DIR, "reports"))
    args = ap.parse_args()
    run(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
