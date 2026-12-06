# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 13 篇
《PCA主成分分析：从特征值分解到自编码器》 — 6.1 手写 PCA：特征值分解、SVD 与 sklearn 对照

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
n = 300
theta = np.deg2rad(30)
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
cov_true = R @ np.diag([9.0, 1.0]) @ R.T
X = rng.multivariate_normal([3.0, -2.0], cov_true, n)

# ---- 方法一：协方差矩阵特征值分解 ----
mu = X.mean(axis=0)
Xc = X - mu
C = np.cov(Xc, rowvar=False)
eigvals, V = np.linalg.eigh(C)
order = np.argsort(eigvals)[::-1]
eigvals, V = eigvals[order], V[:, order]
for j in range(V.shape[1]):                  # 固定符号，便于对照
    if V[0, j] < 0:
        V[:, j] *= -1
ratio = eigvals / eigvals.sum()

# ---- 方法二：直接对中心化数据做 SVD ----
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
svd_eigvals = s ** 2 / (n - 1)

# ---- 方法三：sklearn；仅统一符号后比较方向 ----
sk = PCA().fit(X)
components = sk.components_.copy()
for j in range(2):
    if np.dot(components[j], V[:, j]) < 0:
        components[j] *= -1

Xhat1 = (Xc @ V[:, :1]) @ V[:, :1].T
err1 = np.mean(np.sum((Xc - Xhat1) ** 2, axis=1))
print('样本均值:', np.round(mu, 3))
print('样本协方差矩阵:\n', np.round(C, 3))
print('特征值(降序):', np.round(eigvals, 3))
print('方差贡献率:', np.round(ratio, 4))
print('第一主成分方向:', np.round(V[:, 0], 3))
print(f'第一主成分与x轴夹角: {np.degrees(np.arctan2(V[1, 0], V[0, 0])):.2f} 度')
print('SVD 与协方差特征值最大差:', f'{np.max(np.abs(svd_eigvals - eigvals)):.2e}')
print('sklearn 与手写方向最大差:', f'{np.max(np.abs(components - V)):.2e}')
print(f'保留1维的每样本重构误差: {err1:.4f}; (n-1)/n乘被舍弃特征值: {(n - 1) / n * eigvals[1]:.4f}')
