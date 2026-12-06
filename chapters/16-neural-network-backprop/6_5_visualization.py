# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 16 篇
《神经网络与反向传播：从感知机到多层网络》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

blue, orange, green, red = '#4C72B0', '#DD8452', '#55A868', '#C44E52'
rng = np.random.default_rng(0)


def sci_fmt(v, p):
    """对数轴刻度：写成 1e-3 形式，避免 mathtext 负号缺字"""
    return f'1e{int(np.log10(v))}' if v > 0 else ''

# ---- (a) 噪声 XOR：感知机 vs 单隐层 ----
X0 = rng.normal([0, 0], 0.12, (50, 2)); y0 = np.zeros(50)
X1 = rng.normal([0, 1], 0.12, (50, 2)); y1 = np.ones(50)
X2 = rng.normal([1, 0], 0.12, (50, 2)); y2 = np.ones(50)
X3 = rng.normal([1, 1], 0.12, (50, 2)); y3 = np.zeros(50)
Xx = np.vstack([X0, X1, X2, X3])
yx = np.concatenate([y0, y1, y2, y3])
idx = rng.permutation(len(yx))
Xx, yx = Xx[idx], yx[idx]
Xx_tr, Xx_te, yx_tr, yx_te = train_test_split(Xx, yx, test_size=0.3, random_state=0, stratify=yx)
ys = np.where(yx_tr == 0, -1, 1)

w_p, b_p = np.zeros(2), 0.0
for _ in range(200):
    for xi, yi in zip(Xx_tr, ys):
        if yi * (w_p @ xi + b_p) <= 0:
            w_p += 0.1 * yi * xi
            b_p += 0.1 * yi
per_te = np.mean(np.sign(Xx_te @ w_p + b_p) == np.where(yx_te == 0, -1, 1))

mlp_x = MLPClassifier(hidden_layer_sizes=(8,), activation='tanh', solver='lbfgs',
                      max_iter=5000, random_state=0).fit(Xx_tr, yx_tr)
mlp_x_te = accuracy_score(yx_te, mlp_x.predict(Xx_te))

# ---- (b) 手写 BP 的损失曲线 ----
Xm, ym = make_moons(n_samples=400, noise=0.20, random_state=42)
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.25, random_state=0, stratify=ym)
sc = StandardScaler().fit(Xm_tr)
Xtr, Xte = sc.transform(Xm_tr), sc.transform(Xm_te)
Ytr, Yte = ym_tr.reshape(-1, 1).astype(float), ym_te.reshape(-1, 1).astype(float)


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
    W1, b1, W2, b2 = params
    A1, A2 = forward(params, X)
    n = len(X)
    eps = 1e-12
    loss = -np.mean(Y * np.log(A2 + eps) + (1 - Y) * np.log(1 - A2 + eps))
    dZ2 = (A2 - Y) / n
    gW2, gb2 = A1.T @ dZ2, dZ2.sum(0)
    dZ1 = (dZ2 @ W2.T) * A1 * (1 - A1)
    return loss, [X.T @ dZ1, dZ1.sum(0), gW2, gb2]


params = init_params(2, 16, seed=0)
vel = [np.zeros_like(p) for p in params]
losses = []
for ep in range(3000):
    loss, grads = loss_and_grads(params, Xtr, Ytr)
    for i in range(4):
        vel[i] = 0.9 * vel[i] - 0.5 * grads[i]
        params[i] += vel[i]
    losses.append(loss)
acc_tr = np.mean((forward(params, Xtr)[1] > 0.5) == Ytr)
acc_te = np.mean((forward(params, Xte)[1] > 0.5) == Yte)

# ---- (c) 梯度范数随层深的变化 ----


def layer_grad_norms(name, depth=10, width=64, seed=1):
    r = np.random.default_rng(seed)
    scale = np.sqrt(2 / width) if name == 'relu' else np.sqrt(1 / width)
    Ws = [r.normal(0, scale, (width, width)) for _ in range(depth)]
    a = r.normal(0, 1, (width, 1))
    acts = [a]
    for W in Ws:
        z = W @ a
        a = {'sigmoid': lambda t: 1 / (1 + np.exp(-t)),
             'tanh': np.tanh, 'relu': lambda t: np.maximum(t, 0)}[name](z)
        acts.append(a)
    delta = np.ones_like(acts[-1])
    norms = []
    for l in range(depth - 1, -1, -1):
        if name == 'sigmoid':
            d = delta * acts[l + 1] * (1 - acts[l + 1])
        elif name == 'tanh':
            d = delta * (1 - acts[l + 1] ** 2)
        else:
            d = delta * (acts[l + 1] > 0)
        norms.append(np.linalg.norm(d))
        delta = Ws[l].T @ d
    return norms[::-1]


# ---- (d) 隐层宽度与激活函数 ----
widths = [1, 2, 4, 8, 16, 32]
acc_map = {}
for act, sk_name in [('sigmoid', 'logistic'), ('tanh', 'tanh'), ('relu', 'relu')]:
    acc_map[act] = []
    for h in widths:
        acc = []
        for s in range(3):
            m = MLPClassifier(hidden_layer_sizes=(h,), activation=sk_name, solver='adam',
                              max_iter=2000, random_state=s).fit(Xtr, ym_tr)
            acc.append(accuracy_score(ym_te, m.predict(Xte)))
        acc_map[act].append(np.mean(acc))

fig, ax = plt.subplots(2, 2, figsize=(13, 10))

a = ax[0, 0]
xx, yy = np.meshgrid(np.linspace(-0.6, 1.6, 400), np.linspace(-0.6, 1.6, 400))
G = np.c_[xx.ravel(), yy.ravel()]
Z = mlp_x.predict_proba(G)[:, 1].reshape(xx.shape)
a.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=[blue, orange], alpha=0.20)
for k, c in [(0, blue), (1, orange)]:
    m = yx == k
    a.scatter(Xx[m, 0], Xx[m, 1], s=20, color=c, edgecolors='white', linewidths=0.4)
gx = np.linspace(-0.6, 1.6, 2)
if abs(w_p[1]) > 1e-9:
    a.plot(gx, -(w_p[0] * gx + b_p) / w_p[1], color='black', ls='--', lw=1.8,
           label='感知机边界（线性）')
a.contour(xx, yy, Z, levels=[0.5], colors=['black'], linewidths=1.8)
a.plot([], [], color='black', lw=1.8, label='单隐层边界（非线性）')
a.set_xlim(-0.6, 1.6)
a.set_ylim(-0.6, 1.6)
a.set_aspect('equal')
a.set_title(f'(a) 异或：感知机 {per_te:.2f}，单隐层 {mlp_x_te:.2f}')
a.set_xlabel('$x_1$')
a.set_ylabel('$x_2$')
a.legend(fontsize=9, loc='lower right')
a.grid(alpha=0.2)

b = ax[0, 1]
b.plot(np.arange(1, len(losses) + 1), losses, color=blue, lw=1.8, label='训练损失（BCE）')
b.set_yscale('log')
b.yaxis.set_major_formatter(FuncFormatter(sci_fmt))
b.yaxis.set_minor_formatter(NullFormatter())
b.set_ylim(0.025, 1.0)
b.set_xlabel('全批量迭代轮数')
b.set_ylabel('损失（对数坐标）')
b.set_title('(b) 2-16-1 手写反向传播：3000 轮收敛')
b.text(0.52, 0.62,
       f'初始损失 0.7864\n最终损失 {losses[-1]:.4f}\n训练 {acc_tr:.3f} / 测试 {acc_te:.3f}',
       transform=b.transAxes, fontsize=10.5,
       bbox=dict(boxstyle='round,pad=0.45', fc='white', ec='gray', alpha=0.9))
b.legend(fontsize=9, loc='upper right')
b.grid(alpha=0.25, which='major')

c = ax[1, 0]
layers = np.arange(1, 11)
for name, col, mk in [('sigmoid', red, 'o'), ('tanh', orange, 's'), ('relu', green, '^')]:
    ns = layer_grad_norms(name)
    c.semilogy(layers, ns, marker=mk, color=col, lw=2, ms=6, label=name)
c.yaxis.set_major_formatter(FuncFormatter(sci_fmt))
c.yaxis.set_minor_formatter(NullFormatter())
c.set_xlabel('层号（1 = 最靠近输入）')
c.set_ylabel('该层梯度范数（对数坐标）')
c.set_title('(c) 10 层网络：sigmoid 的梯度传不回底层')
c.annotate(f'{layer_grad_norms("sigmoid")[0]:.1e}', (1, layer_grad_norms("sigmoid")[0]),
           xytext=(2.2, 3e-5), fontsize=9.5, color=red,
           arrowprops=dict(arrowstyle='->', color=red))
c.legend(fontsize=9)
c.grid(alpha=0.25, which='both')

d = ax[1, 1]
for name, col, mk in [('sigmoid', red, 'o'), ('tanh', orange, 's'), ('relu', green, '^')]:
    d.plot(widths, acc_map[name], marker=mk, color=col, lw=2, ms=6, label=name)
d.set_xscale('log', base=2)
d.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:g}'))
d.xaxis.set_minor_formatter(NullFormatter())
d.set_xlabel('隐层单元数（对数坐标）')
d.set_ylabel('测试准确率')
d.set_ylim(0.59, 0.97)
d.set_title('(d) 宽度与激活：ReLU 随宽度持续受益')
d.legend(fontsize=9, loc='lower right')
d.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('16-神经网络与反向传播结果图.png', dpi=150, bbox_inches='tight')
plt.show()
