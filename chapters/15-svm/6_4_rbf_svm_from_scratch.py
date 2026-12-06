# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 15 篇
《支持向量机：最大间隔、对偶与核技巧》 — 6.4 手写 RBF 核 SVM：对偶形式只改一个矩阵

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import make_circles

X, y = make_circles(n_samples=400, factor=0.35, noise=0.10, random_state=42)

def dual_svm_rbf(X, y, C=10.0, gamma=5.0):
    """RBF 核对偶问题：K_ij = exp(-gamma||x_i-x_j||^2)"""
    n = len(y)
    sq = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    K = np.exp(-gamma * sq)
    Q = (y[:, None] * y[None, :]) * K
    res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(n),
                   jac=lambda a: Q @ a - 1, method='SLSQP',
                   bounds=[(0, C)] * n,
                   constraints={'type': 'eq', 'fun': lambda a: a @ y,
                                'jac': lambda a: y},
                   options={'maxiter': 500, 'ftol': 1e-10})
    a = np.clip(res.x, 0, C)
    free = (a > 1e-4) & (a < C - 1e-4)
    b = np.mean([y[i] - (a * y) @ K[i] for i in np.where(free)[0]])
    return a, K, b, res

idx = np.random.default_rng(0).choice(len(y), 160, replace=False)
Xk, yk = X[idx], np.where(y[idx] == 0, -1, 1)
a, K, b, res = dual_svm_rbf(Xk, yk, C=10.0, gamma=5.0)
sv = a > 1e-4
f = K @ (a * yk) + b                     # 训练点上的决策值
print(f'迭代 {res.nit} 次, 成功={res.success}, 对偶目标值={res.fun:.4f}')
print(f'支持向量 {sv.sum()} / {len(yk)}（{sv.sum() / len(yk):.1%}）')
print(f'alpha 分布: 0<a<C 的 {((a > 1e-4) & (a < 10 - 1e-4)).sum()} 个, '
      f'a=C 的 {(a >= 10 - 1e-4).sum()} 个, a=0 的 {(a <= 1e-4).sum()} 个')
print(f'训练准确率: {np.mean(np.sign(f) == yk):.4f}')
print(f'支持向量上 max|y_i f_i - 1| = {np.max(np.abs(yk[sv] * f[sv] - 1)):.4f}')
print(f'alpha 最小值/中位数/最大值: {a.min():.4f} / {np.median(a):.4f} / {a.max():.4f}')
