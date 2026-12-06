# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 12 篇
《KMeans与GMM：从硬划分到软划分》 — 6.3 GMM 与 EM：软划分的威力

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.stats import multivariate_normal
from sklearn.metrics import adjusted_rand_score

# ---- 数据：两个拉长的椭球簇 ----
th = np.pi / 4
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
covB = R @ np.diag([4.0, 0.15]) @ R.T      # 沿 45° 拉长(长短轴标准差之比 sqrt(4/0.15)≈5)
rng = np.random.default_rng(7)
XB = np.vstack([rng.multivariate_normal([0., 0.], covB, 250),
                rng.multivariate_normal([2.5, 3.5], covB, 250)])
yB = np.repeat(np.arange(2), 250)

# kmeans 函数与 6.1 节相同，此处完整粘贴以保证本段可独立运行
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
    """GMM 的 EM 算法：返回 (均值, 协方差, 权重, 责任度, 似然轨迹, 迭代步数)"""
    r = np.random.default_rng(seed)
    n, d = X.shape
    mu = X[r.choice(n, K, replace=False)].copy()          # 随机初始化均值
    cov = np.stack([np.cov(X.T)] * K)                     # 协方差初始化为全局协方差
    pi = np.ones(K) / K
    lls, ll_old = [], -np.inf
    for it in range(n_iter):
        # E步：责任度 gamma_ik = pi_k * N(x_i|mu_k,cov_k) / 归一化
        resp = np.stack([pi[k] * multivariate_normal.pdf(X, mu[k], cov[k])
                         for k in range(K)], axis=1)
        lls.append(np.log(resp.sum(1)).sum())
        resp /= resp.sum(1, keepdims=True)
        # M步：软计数加权更新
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

labK, _, _ = kmeans(XB, 2, seed=42)
print(f"K-Means: ARI = {adjusted_rand_score(yB, labK):.3f}")

runs = [gmm_em(XB, 2, seed=s) for s in range(10)]
n_bad = sum(1 for t in runs if t[4][-1] < -1500)
best = max(runs, key=lambda t: t[4][-1])                  # 取似然最大者
muB, covB_hat, piB, respB, llsB, itB = best
print(f"GMM 10次重启: {n_bad}/10 次陷入坏局部最优(ll≈-1520.5), 最优 ll = {llsB[-1]:.1f}")
print("EM 似然轨迹(最优运行):", " -> ".join(f"{v:.1f}" for v in llsB[:5]),
      f"-> ... -> {llsB[-1]:.1f}  (共{itB}步)")
print(f"估计权重 pi = {np.round(piB, 3)}（真值 0.5/0.5）")
print(f"估计均值 mu =\n{np.round(muB, 2)}（真值 [0,0] 与 [2.5,3.5]）")
print(f"GMM: ARI = {adjusted_rand_score(yB, respB.argmax(1)):.3f}")

m = respB.max(1)
print(f"责任度>0.99 的样本占 {(m > 0.99).mean():.1%}，责任度<0.9 的占 {(m < 0.9).mean():.1%}")
i = int(np.argmin(np.abs(m - 0.5)))
print(f"最典型的边界点 x = {np.round(XB[i], 2)}，责任度 = {np.round(respB[i], 3)}（真标签 {yB[i]}）")
