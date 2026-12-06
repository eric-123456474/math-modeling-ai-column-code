# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 12 篇
《KMeans与GMM：从硬划分到软划分》 — 6.4 选 K：肘部法则 vs BIC

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.stats import multivariate_normal

# ---- 数据 A（与 6.1 节相同）----
rng = np.random.default_rng(2024)
centers = np.array([[0., 0.], [6., 0.], [3., 5.]])
covA = np.array([[0.9, 0.3], [0.3, 0.9]])
XA = np.vstack([rng.multivariate_normal(centers[k], covA, n)
                for k, n in enumerate([300, 100, 50])])

# kmeans 与 gmm_em 与 6.1/6.3 节相同，完整粘贴以保证本段可独立运行
def kmeans(X, K, n_iter=100, seed=0, init="kmeans++"):
    r = np.random.default_rng(seed)
    n = len(X)
    C = [X[r.integers(n)]]
    for _ in range(K - 1):
        d2 = np.min(((X[:, None] - np.array(C)[None])**2).sum(-1), axis=1)
        C.append(X[r.choice(n, p=d2 / d2.sum())])
    C = np.array(C)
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

def gmm_em(X, K, n_iter=200, seed=0, tol=1e-7):
    r = np.random.default_rng(seed)
    n, d = X.shape
    mu = X[r.choice(n, K, replace=False)].copy()
    cov = np.stack([np.cov(X.T)] * K)
    pi = np.ones(K) / K
    lls, ll_old = [], -np.inf
    for it in range(n_iter):
        resp = np.stack([pi[k] * multivariate_normal.pdf(X, mu[k], cov[k])
                         for k in range(K)], axis=1)
        lls.append(np.log(resp.sum(1)).sum())
        resp /= resp.sum(1, keepdims=True)
        Nk = resp.sum(0)
        pi = Nk / n
        mu = (resp.T @ X) / Nk[:, None]
        for k in range(K):
            Xc = X - mu[k]
            cov[k] = (resp[:, k, None] * Xc).T @ Xc / Nk[k] + 1e-9 * np.eye(d)
        if lls[-1] - ll_old < tol * (1 + abs(ll_old)):
            break
        ll_old = lls[-1]
    return mu, cov, pi, resp, lls, it + 1

n, d = XA.shape
print(f"{'K':>2} | {'inertia':>9} | {'GMM对数似然':>11} | {'BIC':>8}")
for K in range(1, 7):
    inertia = min(kmeans(XA, K, seed=s)[2][-1] for s in range(10))   # 10次重启取最优
    ll = max(gmm_em(XA, K, seed=s)[4][-1] for s in range(3))         # 3次重启取最优
    p = K * 2 + K * 2 * 3 // 2 + (K - 1)      # 自由参数: 均值Kd + 协方差Kd(d+1)/2 + 权重K-1
    bic = -2 * ll + p * np.log(n)
    print(f"{K:>2} | {inertia:>9.1f} | {ll:>11.1f} | {bic:>8.1f}")
