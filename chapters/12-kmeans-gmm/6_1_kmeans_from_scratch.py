# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 12 篇
《KMeans与GMM：从硬划分到软划分》 — 6.1 手写 K-Means：球形簇上的完美恢复

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score

rng = np.random.default_rng(2024)
centers = np.array([[0., 0.], [6., 0.], [3., 5.]])     # 真实簇中心
covA = np.array([[0.9, 0.3], [0.3, 0.9]])             # 球形协方差
XA = np.vstack([rng.multivariate_normal(centers[k], covA, n)
                for k, n in enumerate([300, 100, 50])])
yA = np.repeat(np.arange(3), [300, 100, 50])          # 真标签(仅用于评估)

def kmeans(X, K, n_iter=100, seed=0, init="kmeans++"):
    """Lloyd 算法。init='kmeans++' 或 'random'；返回 (标签, 质心, inertia 轨迹)"""
    r = np.random.default_rng(seed)
    n = len(X)
    if init == "kmeans++":                             # 按距离平方概率逐个选
        C = [X[r.integers(n)]]
        for _ in range(K - 1):
            d2 = np.min(((X[:, None] - np.array(C)[None])**2).sum(-1), axis=1)
            C.append(X[r.choice(n, p=d2 / d2.sum())])
        C = np.array(C)
    else:                                              # 纯随机选 K 个点
        C = X[r.choice(n, K, replace=False)].copy()
    hist = []
    for _ in range(n_iter):
        lab = ((X[:, None] - C[None])**2).sum(-1).argmin(1)      # E步: 归入最近簇
        hist.append(((X - C[lab])**2).sum())                     # 记录 inertia
        C_new = np.array([X[lab == k].mean(0) if (lab == k).any() else C[k]
                          for k in range(K)])                    # M步: 质心=簇内均值
        if np.allclose(C_new, C):
            C = C_new
            break
        C = C_new
    return lab, C, hist

lab, C, hist = kmeans(XA, 3, seed=42)
print("inertia 轨迹:", " -> ".join(f"{h:.1f}" for h in hist))
print("估计质心:\n", np.round(C, 2))
print("ARI =", round(adjusted_rand_score(yA, lab), 3))
