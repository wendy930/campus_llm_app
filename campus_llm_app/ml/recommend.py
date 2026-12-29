"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。

    拟合时若传入 item_categories, score() 会对训练集交互数少于 min_inter 的
    冷启动用户使用类目内容 + 物品热度兜底分数。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.item_categories_ = None
        self.min_inter_ = 3

    def fit(self, R, W, item_categories=None, min_inter=3):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        if item_categories is not None and len(item_categories) != m:
            raise ValueError("item_categories length must equal number of items")
        self.item_categories_ = (list(item_categories)
                                 if item_categories is not None else None)
        self.min_inter_ = min_inter
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                # 社交正则: 让关系紧密的用户向量彼此靠近
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    # 目标项梯度为 2*alpha*sum_j W_ij*(P_i-P_j)，因子 2 吸收到 alpha 中
                    self.P_[i] -= self.lr * self.alpha * diff
        return self

    @staticmethod
    def _category_fallback(R, item_categories, min_inter=3):
        """冷启动用户兜底分数: 训练集交互类目计数 + 1e-3 * 归一化物品热度。"""
        n, m = R.shape
        cats = sorted(set(item_categories))
        cat_index = {c: i for i, c in enumerate(cats)}
        item_cat = np.array([cat_index[c] for c in item_categories], dtype=int)
        cat_onehot = np.eye(len(cats), dtype=np.float64)[:, item_cat]
        user_cat = (R > 0).astype(np.float64) @ cat_onehot.T
        content = user_cat @ cat_onehot
        pop = R.sum(axis=0)
        pop_norm = pop / (pop.max() + 1e-9)
        return content + 1e-3 * pop_norm[None, :]

    def score(self, R):
        S = self.P_ @ self.Q_.T
        if self.item_categories_ is not None:
            cold = np.where((R > 0).sum(axis=1) < self.min_inter_)[0]
            if len(cold):
                S = S.copy()
                fallback = self._category_fallback(R, self.item_categories_,
                                                    self.min_inter_)
                S[cold] = fallback[cold]
        return S


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))
