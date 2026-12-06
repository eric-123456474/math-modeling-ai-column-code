# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 09 篇
《逻辑回归与信用违约预测：从S曲线到分类器》 — 6.2 手写梯度下降

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ---- 数据段（与 6.1 节完全相同，保证本段可独立运行）----
rng = np.random.default_rng(2024)
n = 800
income = np.clip(rng.normal(25, 8, n), 6, 60)
dti = np.clip(rng.normal(45, 15, n), 5, 95)
overdue = np.clip(rng.poisson(1.2, n), 0, 5)
z_true = -1.2*(income-25)/8 + 0.7*(dti-45)/15 + 1.1*(overdue-1.2) - 1.0
y = rng.binomial(1, 1/(1+np.exp(-z_true)))
X = np.column_stack([income, dti, overdue])

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
X_tr_s = sc.transform(X_tr)

# ---- 核心算法 ----
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def fit_logistic(X, y, lr=0.5, n_iter=3000):
    """批量梯度下降求解逻辑回归，X 须已标准化"""
    m, d = X.shape
    Xb = np.column_stack([np.ones(m), X])   # 第 0 列补 1，对应截距 b
    w = np.zeros(d + 1)                     # 参数初始化为 0
    losses = []
    for _ in range(n_iter):
        p = sigmoid(Xb @ w)                 # 前向：算概率
        grad = Xb.T @ (p - y) / m           # 梯度 X^T(p-y)/m
        w -= lr * grad                      # 反向：更新参数
        loss = -np.mean(y*np.log(p+1e-12) + (1-y)*np.log(1-p+1e-12))
        losses.append(loss)
    return w, losses

w, losses = fit_logistic(X_tr_s, y_tr)
print("标准化系数(含截距):", w)
print(f"损失: {losses[0]:.4f} -> {losses[-1]:.4f}")
print("前 10 轮损失:", np.round(losses[:10], 4))

# 把系数还原到原始尺度：z = b + Σ w_j (x_j-μ_j)/σ_j
mu, sigma = sc.mean_, sc.scale_
w_raw = w[1:] / sigma
b_raw = w[0] - np.sum(w[1:] * mu / sigma)
print("原始尺度系数:", np.round(w_raw, 4), "截距:", round(b_raw, 4))
print("优势比(每 +1 标准差):", np.round(np.exp(w[1:]), 4))
