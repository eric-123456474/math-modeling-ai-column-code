# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 12 篇
《KMeans与GMM：从硬划分到软划分》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import multivariate_normal
from sklearn.metrics import adjusted_rand_score

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# ---- 数据与算法（与 6.1/6.3/6.4 节相同的种子重算，保证可复现）----
rng = np.random.default_rng(2024)
centers = np.array([[0., 0.], [6., 0.], [3., 5.]])
covA = np.array([[0.9, 0.3], [0.3, 0.9]])
XA = np.vstack([rng.multivariate_normal(centers[k], covA, n)
                for k, n in enumerate([300, 100, 50])])
yA = np.repeat(np.arange(3), [300, 100, 50])

th = np.pi / 4
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
covB = R @ np.diag([4.0, 0.15]) @ R.T
rngB = np.random.default_rng(7)
XB = np.vstack([rngB.multivariate_normal([0., 0.], covB, 250),
                rngB.multivariate_normal([2.5, 3.5], covB, 250)])
yB = np.repeat(np.arange(2), 250)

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

labA, CA, _ = kmeans(XA, 3, seed=42)
labB, _, _ = kmeans(XB, 2, seed=42)
muB, covB_hat, piB, respB, _, _ = max((gmm_em(XB, 2, seed=s) for s in range(10)),
                                      key=lambda t: t[4][-1])
n, d = XA.shape
Ks, inertias, bics = list(range(1, 7)), [], []
for K in Ks:
    inertias.append(min(kmeans(XA, K, seed=s)[2][-1] for s in range(10)))
    ll = max(gmm_em(XA, K, seed=s)[4][-1] for s in range(3))
    bics.append(-2 * ll + (K * 2 + K * 3 + K - 1) * np.log(n))

# ---- 绘图 ----
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
pal = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

a = ax[0, 0]
for k in range(3):
    a.scatter(XA[labA == k, 0], XA[labA == k, 1], s=10, color=pal[k], alpha=0.6)
a.scatter(CA[:, 0], CA[:, 1], marker='*', s=400, c='black', edgecolors='white',
          linewidths=1.5, zorder=5, label='估计质心')
a.scatter(centers[:, 0], centers[:, 1], marker='x', s=120, c='red', linewidths=3,
          zorder=6, label='真实质心')
a.set_title(f'(a) 球形簇：K-Means 完美恢复（ARI={adjusted_rand_score(yA, labA):.3f}）')
a.legend(fontsize=9)

b = ax[0, 1]
for k in range(2):
    b.scatter(XB[labB == k, 0], XB[labB == k, 1], s=10, color=pal[k], alpha=0.6)
b.set_title(f'(b) 拉伸簇：K-Means 硬划分"一刀切"（ARI={adjusted_rand_score(yB, labB):.3f}）')

c = ax[1, 0]
sc = c.scatter(XB[:, 0], XB[:, 1], c=respB[:, 1], s=10, cmap='coolwarm',
               vmin=0, vmax=1, alpha=0.85)
for k in range(2):
    w, V = np.linalg.eigh(covB_hat[k])
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    for nsig, lw in [(1, 1.2), (2, 2.0)]:
        c.add_patch(Ellipse(muB[k], 2 * nsig * np.sqrt(w[1]), 2 * nsig * np.sqrt(w[0]),
                            angle=ang, fill=False, color='black', lw=lw))
c.scatter(muB[:, 0], muB[:, 1], marker='*', s=400, c='black',
          edgecolors='white', linewidths=1.5, zorder=5)
cb = fig.colorbar(sc, ax=c, shrink=0.85)
cb.set_label('责任度 $\\gamma$（属于簇1的概率）')
c.set_title(f'(c) GMM 软划分 + 协方差椭圆（ARI={adjusted_rand_score(yB, respB.argmax(1)):.3f}）')

dd = ax[1, 1]
dd.plot(Ks, inertias, 'o-', color='#4C72B0', lw=2, ms=6, label='inertia（左轴）')
dd.axvline(3, color='#C44E52', ls=':', lw=1.5)
dd.set_xlabel('簇数 K')
dd.set_ylabel('inertia', color='#4C72B0')
dd.tick_params(axis='y', labelcolor='#4C72B0')
dd2 = dd.twinx()
dd2.plot(Ks, bics, 's--', color='#DD8452', lw=2, ms=6, label='BIC（右轴）')
dd2.set_ylabel('BIC', color='#DD8452')
dd2.tick_params(axis='y', labelcolor='#DD8452')
dd.set_title('(d) 选 K：肘部法则与 BIC 都指向 K=3')
h1, l1 = dd.get_legend_handles_labels()
h2, l2 = dd2.get_legend_handles_labels()
dd.legend(h1 + h2, l1 + l2, fontsize=9, loc='upper right')
dd.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('12-KMeans与GMM结果图.png', dpi=150, bbox_inches='tight')
plt.show()
