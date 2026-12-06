# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 16 篇
《神经网络与反向传播：从感知机到多层网络》 — 6.1 感知机 vs 单隐层：异或上的分水岭

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

rng = np.random.default_rng(0)
# 噪声版异或：四个象限各一类，类 0 在 (0,0) 与 (1,1)，类 1 在 (0,1) 与 (1,0)
X0 = rng.normal([0, 0], 0.12, (50, 2)); y0 = np.zeros(50)
X1 = rng.normal([0, 1], 0.12, (50, 2)); y1 = np.ones(50)
X2 = rng.normal([1, 0], 0.12, (50, 2)); y2 = np.ones(50)
X3 = rng.normal([1, 1], 0.12, (50, 2)); y3 = np.zeros(50)
X = np.vstack([X0, X1, X2, X3])
y = np.concatenate([y0, y1, y2, y3])
idx = rng.permutation(len(y))
X, y = X[idx], y[idx]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

def perceptron(X, y, lr=0.1, epochs=200):
    """感知机学习规则：只在分错时更新 w 和 b"""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y):
            if yi * (w @ xi + b) <= 0:
                w += lr * yi * xi
                b += lr * yi
    return w, b

ys_tr = np.where(ytr == 0, -1, 1)
ys_te = np.where(yte == 0, -1, 1)
w, b = perceptron(Xtr, ys_tr)
print(f'感知机 w = {np.round(w, 4)}, b = {b:.4f}')
print(f'感知机 训练/测试准确率: {np.mean(np.sign(Xtr @ w + b) == ys_tr):.4f} / '
      f'{np.mean(np.sign(Xte @ w + b) == ys_te):.4f}')

mlp = MLPClassifier(hidden_layer_sizes=(8,), activation='tanh', solver='lbfgs',
                    max_iter=5000, random_state=0).fit(Xtr, ytr)
print(f'单隐层(8, tanh) 训练/测试准确率: '
      f'{accuracy_score(ytr, mlp.predict(Xtr)):.4f} / '
      f'{accuracy_score(yte, mlp.predict(Xte)):.4f}')
print(f'网络层数: {mlp.n_layers_}, 参数量: '
      f'{sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)}')
