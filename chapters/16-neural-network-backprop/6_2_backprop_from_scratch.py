# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 16 篇
《神经网络与反向传播：从感知机到多层网络》 — 6.2 手写两层网络与反向传播

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=400, noise=0.20, random_state=42)
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(X, y, test_size=0.25,
                                              random_state=0, stratify=y)
sc = StandardScaler().fit(Xm_tr)
Xtr, Xte = sc.transform(Xm_tr), sc.transform(Xm_te)
Ytr = ym_tr.reshape(-1, 1).astype(float)
Yte = ym_te.reshape(-1, 1).astype(float)

def init_params(n_in=2, n_h=16, seed=0):
    r = np.random.default_rng(seed)
    return [r.normal(0, np.sqrt(1 / n_in), (n_in, n_h)), np.zeros(n_h),
            r.normal(0, np.sqrt(1 / n_h), (n_h, 1)), np.zeros(1)]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def forward(params, X):
    W1, b1, W2, b2 = params
    A1 = sigmoid(X @ W1 + b1)
    return A1, sigmoid(A1 @ W2 + b2)

def loss_and_grads(params, X, Y):
    """返回 BCE 损失与四个参数的解析梯度"""
    W1, b1, W2, b2 = params
    A1, A2 = forward(params, X)
    n = len(X)
    eps = 1e-12
    loss = -np.mean(Y * np.log(A2 + eps) + (1 - Y) * np.log(1 - A2 + eps))
    dZ2 = (A2 - Y) / n                 # 输出层误差
    gW2, gb2 = A1.T @ dZ2, dZ2.sum(0)
    dZ1 = (dZ2 @ W2.T) * A1 * (1 - A1)  # 误差回传到隐层
    return loss, [X.T @ dZ1, dZ1.sum(0), gW2, gb2]

params = init_params(2, 16, seed=0)
loss0, _ = loss_and_grads(params, Xtr, Ytr)
vel = [np.zeros_like(p) for p in params]
losses = []
for ep in range(3000):
    loss, grads = loss_and_grads(params, Xtr, Ytr)
    for i in range(4):                  # momentum 更新
        vel[i] = 0.9 * vel[i] - 0.5 * grads[i]
        params[i] += vel[i]
    losses.append(loss)

A2tr = forward(params, Xtr)[1]
A2te = forward(params, Xte)[1]
print('结构 2-16-1，3000 轮全批量梯度下降 + momentum')
print(f'初始损失 {loss0:.4f} -> 最终损失 {losses[-1]:.4f}')
print(f'训练/测试准确率: {np.mean((A2tr > 0.5) == Ytr):.4f} / '
      f'{np.mean((A2te > 0.5) == Yte):.4f}')
print('损失快照(每 500 轮):',
      [f'{losses[i]:.4f}' for i in [0, 500, 1000, 1500, 2000, 2500, 2999]])

# ---- 数值梯度校验：用中心差分逐元素估计梯度 ----
_, grads = loss_and_grads(params, Xtr[:20], Ytr[:20])
num_grads, h = [], 1e-5
for p, g in zip(params, grads):
    ng = np.zeros_like(p)
    it = np.nditer(p, flags=['multi_index'])
    for _ in it:
        j = it.multi_index
        old = p[j]
        p[j] = old + h
        lp, _ = loss_and_grads(params, Xtr[:20], Ytr[:20])
        p[j] = old - h
        lm, _ = loss_and_grads(params, Xtr[:20], Ytr[:20])
        p[j] = old
        ng[j] = (lp - lm) / (2 * h)
    num_grads.append(ng)
rels = [np.linalg.norm(g - ng) / (np.linalg.norm(g) + np.linalg.norm(ng) + 1e-12)
        for g, ng in zip(grads, num_grads)]
print('解析梯度与数值梯度的相对误差:', ' / '.join(f'{r:.2e}' for r in rels))
print(f'最大相对误差: {max(rels):.2e}')
