# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 15 篇
《支持向量机：最大间隔、对偶与核技巧》 — 6.1 手写对偶 QP：最大间隔与稀疏性

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X, y = make_blobs(n_samples=200, centers=[[-1.8, -1.6], [1.8, 1.6]],
                  cluster_std=0.75, random_state=7)
y = np.where(y == 0, -1, 1)                    # 统一成 ±1 标签
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

def dual_svm(X, y, C=1e3):
    """对偶问题：min 0.5 a'Qa - Σa, s.t. 0<=a<=C, Σ a_i y_i = 0"""
    n = len(y)
    K = X @ X.T
    Q = (y[:, None] * y[None, :]) * K
    res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(n),
                   jac=lambda a: Q @ a - 1, method='SLSQP',
                   bounds=[(0, C)] * n,
                   constraints={'type': 'eq', 'fun': lambda a: a @ y,
                                'jac': lambda a: y},
                   options={'maxiter': 500, 'ftol': 1e-10})
    a = np.clip(res.x, 0, C)
    w = X.T @ (a * y)                          # w = Σ a_i y_i x_i
    free = (a > 1e-4) & (a < C - 1e-4)         # 自由支持向量，用来定 b
    b = np.mean(y[free] - X[free] @ w)
    return a, w, b, res

a, w, b, res = dual_svm(Xtr, ytr)
sv = a > 1e-4
margin = 2 / np.linalg.norm(w)
f = lambda Z: Z @ w + b
print(f'迭代 {res.nit} 次, 成功={res.success}')
print(f'w = {np.round(w, 4)}, b = {b:.4f}')
print(f'||w|| = {np.linalg.norm(w):.4f}, 间隔宽度 2/||w|| = {margin:.4f}')
print(f'支持向量 {sv.sum()} / {len(ytr)}')
print(f'支持向量的 alpha = {np.round(a[sv], 4)}, 标签 = {ytr[sv]}')
print(f'Σ alpha_i y_i = {a @ ytr:.6f}')
print(f'训练/测试准确率: {np.mean(np.sign(f(Xtr)) == ytr):.4f} / '
      f'{np.mean(np.sign(f(Xte)) == yte):.4f}')

sk = SVC(kernel='linear', C=1e3, tol=1e-6).fit(Xtr, ytr)
print(f'sklearn 间隔宽度 {2 / np.linalg.norm(sk.coef_[0]):.4f}，'
      f'支持向量 {sk.n_support_.sum()}，测试准确率 {accuracy_score(yte, sk.predict(Xte)):.4f}')
cos = abs(w @ sk.coef_[0]) / (np.linalg.norm(w) * np.linalg.norm(sk.coef_[0]))
print(f'两模型超平面夹角: {np.degrees(np.arccos(np.clip(cos, 0, 1))):.3f} 度')

yi_fi = ytr * f(Xtr)
print(f'\nKKT 检查: min y_i f(x_i) = {yi_fi.min():.4f}')
print(f'支持向量上 max|y_i f(x_i) - 1| = {np.max(np.abs(yi_fi[sv] - 1)):.4f}')
print(f'非支持向量上 min y_i f(x_i) = {yi_fi[~sv].min():.4f}')
