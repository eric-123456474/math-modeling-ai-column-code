# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 15 篇
《支持向量机：最大间隔、对偶与核技巧》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from sklearn.datasets import make_blobs, make_classification, make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

blue, orange, green, red = '#4C72B0', '#DD8452', '#55A868', '#C44E52'

# ---- (a) 线性可分：最大间隔与支持向量 ----
X, y = make_blobs(n_samples=200, centers=[[-1.8, -1.6], [1.8, 1.6]],
                  cluster_std=0.75, random_state=7)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
m_lin = SVC(kernel='linear', C=1e3, tol=1e-6).fit(Xtr, ytr)
w, b = m_lin.coef_[0], m_lin.intercept_[0]
margin = 2 / np.linalg.norm(w)

# ---- (b) 软间隔：C 的作用 ----
Xo, yo = make_classification(n_samples=300, n_features=2, n_redundant=0,
                             n_informative=2, n_clusters_per_class=1,
                             class_sep=0.9, flip_y=0.06, random_state=3)
Xo_tr, Xo_te, yo_tr, yo_te = train_test_split(Xo, yo, test_size=0.3,
                                              random_state=0, stratify=yo)
Cs = [0.01, 0.1, 1.0, 10.0, 100.0]
margins, sv_ratio = [], []
for C in Cs:
    m = SVC(kernel='linear', C=C).fit(Xo_tr, yo_tr)
    margins.append(2 / np.linalg.norm(m.coef_[0]))
    sv_ratio.append(m.n_support_.sum() / len(yo_tr))

# ---- (c) 同心圆：线性核 vs RBF 核 ----
Xc, yc = make_circles(n_samples=400, factor=0.35, noise=0.10, random_state=42)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.3,
                                              random_state=0, stratify=yc)
lin = SVC(kernel='linear', C=1.0).fit(Xc_tr, yc_tr)
rbf = SVC(kernel='rbf', C=1.0, gamma=5.0).fit(Xc_tr, yc_tr)

# ---- (d) gamma 扫描 ----
gammas = [0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
g_tr, g_te, g_sv = [], [], []
for g in gammas:
    m = SVC(kernel='rbf', C=1.0, gamma=g).fit(Xc_tr, yc_tr)
    g_tr.append(accuracy_score(yc_tr, m.predict(Xc_tr)))
    g_te.append(accuracy_score(yc_te, m.predict(Xc_te)))
    g_sv.append(m.n_support_.sum())

fig, ax = plt.subplots(2, 2, figsize=(13, 10))

a = ax[0, 0]
xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 400),
                     np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 400))
G = np.c_[xx.ravel(), yy.ravel()]
Z = a.contourf(xx, yy, (G @ w + b).reshape(xx.shape), levels=[-1e9, 0, 1e9],
               colors=[blue, orange], alpha=0.16)
for lev, ls in [(1, '--'), (-1, '--')]:
    a.contour(xx, yy, (G @ w + b).reshape(xx.shape), levels=[lev],
              colors=[red], linestyles=ls, linewidths=1.4)
a.contour(xx, yy, (G @ w + b).reshape(xx.shape), levels=[0], colors=['black'], linewidths=1.8)
for k, c in [(-1, blue), (1, orange)]:
    m = ytr == k
    a.scatter(Xtr[m, 0], Xtr[m, 1], s=26, color=c, edgecolors='white', linewidths=0.5)
a.scatter(Xtr[m_lin.support_, 0], Xtr[m_lin.support_, 1], s=190, facecolors='none',
          edgecolors='black', linewidths=1.8, zorder=5, label='支持向量')
a.set_title(f'(a) 最大间隔：{m_lin.support_.size} 个支持向量决定边界（$2/\\|w\\|$={margin:.3f}）')
a.set_xlabel('$x_1$')
a.set_ylabel('$x_2$')
a.legend(fontsize=9, loc='lower right')
a.grid(alpha=0.2)

b = ax[0, 1]
xs = np.arange(len(Cs))
b.plot(xs, margins, 'o-', color=blue, lw=2, ms=7, label='间隔宽度 $2/\\|w\\|$')
b.set_xticks(xs)
b.set_xticklabels([str(c) for c in Cs])
b.set_xlabel('惩罚系数 C')
b.set_ylabel('间隔宽度', color=blue)
b.tick_params(axis='y', labelcolor=blue)
b2 = b.twinx()
b2.bar(xs, [r * 100 for r in sv_ratio], width=0.45, color=orange, alpha=0.35,
       label='支持向量比例')
b2.set_ylabel('支持向量比例（%）', color=orange)
b2.tick_params(axis='y', labelcolor=orange)
b2.set_ylim(0, 85)
for i, r in enumerate(sv_ratio):                      # 比例标在柱内底部，避免与折线重叠
    b2.text(i, r * 100 / 2, f'{r:.0%}', ha='center', va='center', fontsize=9,
            color='#8a4b1f', zorder=10)
b.set_title('(b) C 越小：间隔越宽、支持向量越多（正则越强）')
h1, l1 = b.get_legend_handles_labels()
h2, l2 = b2.get_legend_handles_labels()
b.legend(h1 + h2, l1 + l2, fontsize=9, loc='center right')
b.grid(alpha=0.2)

c = ax[1, 0]
xx2, yy2 = np.meshgrid(np.linspace(Xc[:, 0].min() - 0.2, Xc[:, 0].max() + 0.2, 400),
                       np.linspace(Xc[:, 1].min() - 0.2, Xc[:, 1].max() + 0.2, 400))
G2 = np.c_[xx2.ravel(), yy2.ravel()]
Z2 = rbf.decision_function(G2).reshape(xx2.shape)
c.contourf(xx2, yy2, Z2, levels=[-1e9, 0, 1e9], colors=[blue, orange], alpha=0.18)
c.contour(xx2, yy2, lin.decision_function(G2).reshape(xx2.shape), levels=[0],
          colors=['black'], linestyles='--', linewidths=1.8)
for k, col in [(0, blue), (1, orange)]:
    m = yc_tr == k
    c.scatter(Xc_tr[m, 0], Xc_tr[m, 1], s=22, color=col, edgecolors='white',
              linewidths=0.5, label=f'类别 {k}')
c.plot([], [], color='black', ls='--', lw=1.8, label='线性核边界')
c.text(-0.95, 1.02, f'线性核 {accuracy_score(yc_te, lin.predict(Xc_te)):.2f}', fontsize=10)
c.text(0.12, 1.02, f'RBF 核 {accuracy_score(yc_te, rbf.predict(Xc_te)):.2f}', fontsize=10)
c.set_title('(c) 同心圆：线性核只能画一刀，RBF 核把它弯成圆')
c.set_xlabel('$x_1$')
c.set_ylabel('$x_2$')
c.set_xlim(xx2.min(), xx2.max())
c.set_ylim(yy2.min(), yy2.max())
c.legend(fontsize=9, loc='lower right')
c.grid(alpha=0.2)

d = ax[1, 1]
d.plot(gammas, g_tr, 'o-', color=blue, lw=2, ms=6, label='训练准确率')
d.plot(gammas, g_te, 's--', color=orange, lw=2, ms=6, label='测试准确率')
d.set_xscale('log')
d.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:g}'))
d.xaxis.set_minor_formatter(NullFormatter())
d.set_xlabel('gamma（对数坐标）')
d.set_ylabel('准确率')
d.set_ylim(0.68, 1.03)
d.set_title('(d) gamma：太小欠拟合，太大边界过碎')
d2 = d.twinx()
d2.plot(gammas, g_sv, '^:', color=green, lw=1.6, ms=6, label='支持向量数')
d2.set_ylabel('支持向量数', color=green)
d2.tick_params(axis='y', labelcolor=green)
d2.set_ylim(0, 320)
d.annotate('欠拟合', (0.05, 0.725), xytext=(0.065, 0.78),
           arrowprops=dict(arrowstyle='->', color=red), color=red, fontsize=10)
d.annotate('边界过碎', (100, 0.9917), xytext=(8, 0.90),
           arrowprops=dict(arrowstyle='->', color=red), color=red, fontsize=10)
h1, l1 = d.get_legend_handles_labels()
h2, l2 = d2.get_legend_handles_labels()
d.legend(h1 + h2, l1 + l2, fontsize=9, loc='lower right')
d.grid(alpha=0.2)

plt.tight_layout()
plt.savefig('15-支持向量机结果图.png', dpi=150, bbox_inches='tight')
plt.show()
