# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 12 篇
《KMeans与GMM：从硬划分到软划分》 — 6.2 初始化敏感性：Lloyd 只保证局部最优

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score

# ---- 数据：同一直线上的 4 个簇，两端簇很小 ----
rng = np.random.default_rng(11)
centers = np.array([[0., 0.], [4., 0.], [8., 0.], [12., 0.]])
sizes = [25, 200, 200, 25]
X = np.vstack([rng.multivariate_normal(centers[k], 0.5 * np.eye(2), sizes[k])
               for k in range(4)])
y = np.repeat(np.arange(4), sizes)

# kmeans 函数与 6.1 节相同，此处完整粘贴以保证本段可独立运行
def kmeans(X, K, n_iter=100, seed=0, init="kmeans++"):
    r = np.random.default_rng(seed)
    n = len(X)
    if init == "kmeans++":
        C = [X[r.integers(n)]]
        for _ in range(K - 1):
            d2 = np.min(((X[:, None] - np.array(C)[None])**2).sum(-1), axis=1)
            C.append(X[r.choice(n, p=d2 / d2.sum())])
        C = np.array(C)
    else:
        C = X[r.choice(n, K, replace=False)].copy()
    hist = []
    for _ in range(n_iter):
        lab = ((X[:, None] - C[None])**2).sum(-1).argmin(1)
        hist.append(((X - C[lab])**2).sum())
        C_new = np.array([X[lab == k].mean(0) if (lab == k).any() else C[k]
                          for k in range(K)])
        if np.allclose(C_new, C):
            C = C_new
            break
        C = C_new
    return lab, C, hist

for init in ["random", "kmeans++"]:
    res = [kmeans(X, 4, seed=s, init=init) for s in range(20)]
    ins = [r[2][-1] for r in res]
    aris = [adjusted_rand_score(y, r[0]) for r in res]
    n_best = sum(1 for v in ins if abs(v - min(ins)) < 1e-6)
    print(f"{init:>9}: {n_best}/20 次找到全局最优(inertia={min(ins):.1f}), "
          f"最差局部最优 inertia={max(ins):.1f}, 对应 ARI={aris[int(np.argmax(ins))]:.3f}")
