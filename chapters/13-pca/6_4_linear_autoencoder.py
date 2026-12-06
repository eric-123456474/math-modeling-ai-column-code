# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 13 篇
《PCA主成分分析：从特征值分解到自编码器》 — 6.4 线性自编码器：梯度下降能否找到 PCA？

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np

# ---- 数据与 PCA（与 6.1 节相同）----
rng = np.random.default_rng(42)
n = 300
theta = np.deg2rad(30)
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
cov_true = R @ np.diag([9.0, 1.0]) @ R.T
X = rng.multivariate_normal([3.0, -2.0], cov_true, n)
mu = X.mean(axis=0)
Xc = X - mu
C = np.cov(Xc, rowvar=False)
eigvals, V = np.linalg.eigh(C)
order = np.argsort(eigvals)[::-1]
eigvals, V = eigvals[order], V[:, order]
for j in range(2):
    if V[0, j] < 0:
        V[:, j] *= -1
pca_rec = (Xc @ V[:, :1]) @ V[:, :1].T
pca_mse = np.mean((pca_rec - Xc) ** 2)

# ---- 单隐单元线性自编码器：Xc -> H -> Y ----
rng_ae = np.random.default_rng(7)
W1 = rng_ae.normal(0, 0.3, (2, 1))
b1 = np.zeros(1)
W2 = rng_ae.normal(0, 0.3, (1, 2))
b2 = np.zeros(2)
params = [W1, b1, W2, b2]
m = [np.zeros_like(p) for p in params]
v = [np.zeros_like(p) for p in params]
lr, beta1, beta2, eps = 0.03, 0.9, 0.999, 1e-8
losses = []
for t in range(1, 4001):
    H = Xc @ W1 + b1
    Y = H @ W2 + b2
    E = Y - Xc
    loss = np.mean(E ** 2)
    losses.append(loss)

    dY = 2 * E / E.size
    dH = dY @ W2.T
    grads = [Xc.T @ dH, dH.sum(axis=0), H.T @ dY, dY.sum(axis=0)]
    for i in range(4):                       # Adam 更新四个参数
        m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
        v[i] = beta2 * v[i] + (1 - beta2) * grads[i] ** 2
        mhat = m[i] / (1 - beta1 ** t)
        vhat = v[i] / (1 - beta2 ** t)
        params[i] -= lr * mhat / (np.sqrt(vhat) + eps)
    W1, b1, W2, b2 = params

H = Xc @ W1 + b1
Y = H @ W2 + b2
ae_mse = np.mean((Y - Xc) ** 2)
decoder_direction = W2[0, :]
cos_angle = abs(np.dot(decoder_direction, V[:, 0]) / np.linalg.norm(decoder_direction))
angle = np.degrees(np.arccos(np.clip(cos_angle, 0, 1)))
pc_coord = Xc @ V[:, 0]
corr = np.corrcoef(H[:, 0], pc_coord)[0, 1]

print(f'训练轮数: {len(losses)}; 初始损失: {losses[0]:.4f}; 最终损失: {losses[-1]:.4f}')
print(f'PCA 逐特征重构MSE: {pca_mse:.6f}')
print(f'线性自编码器逐特征重构MSE: {ae_mse:.6f}')
print(f'解码器方向与第一主成分夹角: {angle:.4f} 度')
print(f'隐层坐标与第一主成分坐标相关系数: {corr:.6f}')
print('编码器权重:\n', np.round(W1, 3))
print('解码器权重:\n', np.round(W2, 3))
