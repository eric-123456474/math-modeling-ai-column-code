# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 13 篇
《PCA主成分分析：从特征值分解到自编码器》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# ---- 二维数据与 PCA（与 6.1 节相同）----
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
ratio = eigvals / eigvals.sum()
Xhat1 = (Xc @ V[:, :1]) @ V[:, :1].T + mu
pca_mse = np.mean((Xhat1 - X) ** 2)

# ---- 数字数据与降噪（与 6.2/6.3 节相同）----
Xd, yd = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    Xd, yd, test_size=0.25, random_state=42, stratify=yd)
pca = PCA().fit(X_train)
cum = np.cumsum(pca.explained_variance_ratio_)
k90 = int(np.argmax(cum >= 0.90) + 1)
rng_noise = np.random.default_rng(123)
X_noisy = X_test + rng_noise.normal(0, 3.0, X_test.shape)
noisy_errors = []
for k in range(1, 65):
    W = pca.components_[:k]
    rec = (X_noisy - pca.mean_) @ W.T @ W + pca.mean_
    noisy_errors.append(np.mean((rec - X_test) ** 2))
best_k = int(np.argmin(noisy_errors) + 1)
idx = int(np.where(y_test == 7)[0][0])
W10 = pca.components_[:10]
Wbest = pca.components_[:best_k]
rec10 = (X_noisy[idx] - pca.mean_) @ W10.T @ W10 + pca.mean_
recbest = (X_noisy[idx] - pca.mean_) @ Wbest.T @ Wbest + pca.mean_

# ---- 线性自编码器（与 6.4 节相同）----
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
    losses.append(np.mean(E ** 2))
    dY = 2 * E / E.size
    dH = dY @ W2.T
    grads = [Xc.T @ dH, dH.sum(axis=0), H.T @ dY, dY.sum(axis=0)]
    for i in range(4):
        m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
        v[i] = beta2 * v[i] + (1 - beta2) * grads[i] ** 2
        mhat = m[i] / (1 - beta1 ** t)
        vhat = v[i] / (1 - beta2 ** t)
        params[i] -= lr * mhat / (np.sqrt(vhat) + eps)
    W1, b1, W2, b2 = params
H = Xc @ W1 + b1
Y = H @ W2 + b2
ae_mse = np.mean((Y - Xc) ** 2)
cos_angle = abs(np.dot(W2[0, :], V[:, 0]) / np.linalg.norm(W2[0, :]))
angle = np.degrees(np.arccos(np.clip(cos_angle, 0, 1)))
corr = np.corrcoef(H[:, 0], Xc @ V[:, 0])[0, 1]

# ---- 四联图 ----
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
blue, orange, green, red = '#4C72B0', '#DD8452', '#55A868', '#C44E52'

a = ax[0, 0]
a.scatter(X[:, 0], X[:, 1], s=13, color=blue, alpha=0.45, label='原始样本')
a.scatter(Xhat1[::5, 0], Xhat1[::5, 1], s=10, color=orange, alpha=0.55,
          label='第一主成分投影')
for i in range(0, n, 15):
    a.plot([X[i, 0], Xhat1[i, 0]], [X[i, 1], Xhat1[i, 1]],
           color='gray', lw=0.5, alpha=0.35)
for j, color in enumerate([red, green]):
    length = 3 * np.sqrt(eigvals[j])
    a.arrow(mu[0], mu[1], length * V[0, j], length * V[1, j],
            width=0.035, head_width=0.3, length_includes_head=True,
            color=color, zorder=5)
a.scatter(*mu, marker='*', s=240, c='black', edgecolors='white', zorder=6)
a.text(mu[0] + 4.4, mu[1] + 2.0, f'PC1（{ratio[0]:.1%}）', color=red, fontsize=11)
a.text(mu[0] - 2.4, mu[1] + 2.0, f'PC2（{ratio[1]:.1%}）', color=green, fontsize=11)
a.set_title('(a) 主成分是数据方差最大的正交方向')
a.set_xlabel('$x_1$')
a.set_ylabel('$x_2$')
a.set_aspect('equal', adjustable='box')
a.legend(fontsize=9, loc='lower right')
a.grid(alpha=0.2)

b = ax[0, 1]
ks = np.arange(1, 65)
b.bar(ks, pca.explained_variance_ratio_, color=blue, alpha=0.45,
      label='单个主成分方差贡献率')
b.set_xlabel('保留维数 k')
b.set_ylabel('单个方差贡献率', color=blue)
b.tick_params(axis='y', labelcolor=blue)
b2 = b.twinx()
b2.plot(ks, cum, color=orange, lw=2.2, label='累计方差贡献率')
b2.axhline(0.90, color=red, ls=':', lw=1.5)
b2.axvline(k90, color=red, ls=':', lw=1.5)
b2.scatter([k90], [cum[k90 - 1]], color=red, s=45, zorder=5)
b2.annotate(f'k={k90}, {cum[k90 - 1]:.2%}', (k90, cum[k90 - 1]),
            xytext=(29, 0.76), arrowprops=dict(arrowstyle='->', color=red),
            color=red, fontsize=11)
b2.set_ylim(0, 1.04)
b2.set_ylabel('累计方差贡献率', color=orange)
b2.tick_params(axis='y', labelcolor=orange)
b.set_title('(b) 64 维手写数字：21 维保留约 90% 方差')
b.grid(alpha=0.2)

c = ax[1, 0]
c.axis('off')
c.set_title(f'(c) PCA 降噪：k={best_k} 时测试 MSE 最小（{noisy_errors[best_k - 1]:.2f}）')
images = [X_test[idx], X_noisy[idx], rec10, recbest]
titles = ['干净原图', '加噪图像', 'PCA 重构（k=10）', f'PCA 重构（k={best_k}）']
for i, (image, title) in enumerate(zip(images, titles)):
    iax = c.inset_axes([0.02 + i * 0.245, 0.25, 0.22, 0.55])
    iax.imshow(image.reshape(8, 8), cmap='gray_r', interpolation='nearest')
    iax.set_title(title, fontsize=10, pad=8)
    iax.set_xticks([])
    iax.set_yticks([])
c.text(0.5, 0.10,
       f'加噪 MSE=9.0074  →  最优重构 MSE={noisy_errors[best_k - 1]:.4f}（下降 45.9%）',
       transform=c.transAxes, ha='center', fontsize=11, color=red)

d = ax[1, 1]
d.plot(np.arange(1, len(losses) + 1), losses, color=green, lw=1.8,
       label='线性自编码器训练损失')
d.axhline(pca_mse, color=red, ls='--', lw=1.8, label=f'PCA 重构 MSE={pca_mse:.6f}')
d.scatter([4000], [ae_mse], color=blue, s=45, zorder=5, label='自编码器最终 MSE')
d.set_xscale('log')
d.set_xlabel('训练轮数（对数坐标）')
d.set_ylabel('逐特征重构 MSE')
d.set_ylim(0.35, 5.25)
d.set_title('(d) 线性自编码器收敛到 PCA 的同一主成分')
d.text(0.46, 0.58,
       f'最终 MSE：{ae_mse:.6f}\n方向夹角：{angle:.4f}°\n隐坐标相关系数：{corr:.6f}',
       transform=d.transAxes, fontsize=11,
       bbox=dict(boxstyle='round,pad=0.45', facecolor='white', edgecolor='gray', alpha=0.9))
d.legend(fontsize=9, loc='upper right')
d.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('13-PCA结果图.png', dpi=150, bbox_inches='tight')
plt.show()
