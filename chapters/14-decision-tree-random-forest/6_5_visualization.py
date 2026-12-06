# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 14 篇
《决策树与随机森林：从单树到集成》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.inspection import permutation_importance

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

blue, orange, green, red = '#4C72B0', '#DD8452', '#55A868', '#C44E52'

# ---- (a) moons 数据 + 深度 4 的划分边界 ----
X, y = make_moons(n_samples=400, noise=0.25, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
t4 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=0).fit(Xtr, ytr)
xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 0.4, X[:, 0].max() + 0.4, 400),
                     np.linspace(X[:, 1].min() - 0.4, X[:, 1].max() + 0.4, 400))
Z = t4.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
root_f, root_t = t4.tree_.feature[0], t4.tree_.threshold[0]

# ---- (b) 深度与过拟合 ----
Xb, yb = load_breast_cancer(return_X_y=True)
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xb, yb, test_size=0.25, random_state=42, stratify=yb)
depths = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, None]
train_acc, test_acc = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr2, ytr2)
    train_acc.append(accuracy_score(ytr2, m.predict(Xtr2)))
    test_acc.append(accuracy_score(yte2, m.predict(Xte2)))

# ---- (c) 树数量与准确率 ----
ns = [1, 2, 3, 5, 8, 10, 15, 25, 40, 60, 100, 150, 200]
single, forest, oob = [], [], []
for n in ns:
    rf = RandomForestClassifier(n_estimators=n, oob_score=(n >= 25),
                                random_state=0, n_jobs=-1).fit(Xtr2, ytr2)
    forest.append(accuracy_score(yte2, rf.predict(Xte2)))
    oob.append(rf.oob_score_ if n >= 25 else np.nan)
    rng = np.random.default_rng(0)
    accs = []
    for _ in range(min(n, 40)):
        idx = rng.integers(0, len(ytr2), len(ytr2))
        t = DecisionTreeClassifier(random_state=0).fit(Xtr2[idx], ytr2[idx])
        accs.append(accuracy_score(yte2, t.predict(Xte2)))
    single.append(np.mean(accs))

# ---- (d) 两种特征重要性 ----
Xi, yi = load_iris(return_X_y=True)
rng = np.random.default_rng(0)
Xa = np.hstack([Xi, rng.uniform(0, 1, (len(yi), 5))])
Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(Xa, yi, test_size=0.3, random_state=0, stratify=yi)
rf = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1).fit(Xa_tr, ya_tr)
imp = rf.feature_importances_
perm = permutation_importance(rf, Xa_te, ya_te, n_repeats=30, random_state=0, n_jobs=-1)
labels = ['花萼长', '花萼宽', '花瓣长', '花瓣宽', '噪声×5']
imp_g = [imp[0], imp[1], imp[2], imp[3], imp[4:].sum()]
perm_g = [perm.importances_mean[0], perm.importances_mean[1], perm.importances_mean[2],
          perm.importances_mean[3], perm.importances_mean[4:].sum()]

fig, ax = plt.subplots(2, 2, figsize=(13, 10))

a = ax[0, 0]
a.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=[blue, orange], alpha=0.18)
for k, c in enumerate([blue, orange]):
    m = ytr == k
    a.scatter(Xtr[m, 0], Xtr[m, 1], s=22, color=c, edgecolors='white',
              linewidths=0.5, label=f'类别 {k} 训练样本')
a.axvline(root_t, color=red, ls='--', lw=1.6,
          label=f'根节点分裂：$x_{root_f + 1}={root_t:.2f}$')
a.set_title(f'(a) 深度 4 的决策树：轴对齐分段边界（测试准确率 '
            f'{accuracy_score(yte, t4.predict(Xte)):.3f}）')
a.set_xlabel('$x_1$')
a.set_ylabel('$x_2$')
a.legend(fontsize=9, loc='upper right')
a.grid(alpha=0.2)

b = ax[0, 1]
xs = np.arange(len(depths))
b.plot(xs, train_acc, 'o-', color=blue, lw=2, ms=6, label='训练准确率')
b.plot(xs, test_acc, 's-', color=orange, lw=2, ms=6, label='测试准确率')
b.axvline(3, color=red, ls=':', lw=1.5)
b.annotate('测试最优：深度 4', (3, test_acc[3]), xytext=(4.3, 0.975),
           arrowprops=dict(arrowstyle='->', color=red), color=red, fontsize=10)
b.fill_between(xs, test_acc, train_acc, color=red, alpha=0.10)
b.set_xticks(xs)
b.set_xticklabels([str(d) for d in depths], rotation=0, fontsize=9)
b.set_xlabel('max_depth（None 表示不限制）')
b.set_ylabel('准确率')
b.set_ylim(0.88, 1.015)
b.set_title('(b) 树越深：训练集满分，测试集反而回落')
b.legend(fontsize=9, loc='lower right')
b.grid(alpha=0.25)

c = ax[1, 0]
c.plot(ns, single, 'o--', color=orange, lw=2, ms=5, label='单树（bootstrap 平均）')
c.plot(ns, forest, 'o-', color=green, lw=2.2, ms=6, label='随机森林')
c.plot(ns, oob, '^:', color=blue, lw=1.8, ms=6, label='OOB 估计（≥25 棵）')
c.set_xscale('log')
c.set_xlabel('树的数量（对数坐标）')
c.set_ylabel('测试准确率')
c.set_ylim(0.905, 0.98)
c.set_title('(c) 集成把单树的波动压平')
c.legend(fontsize=9, loc='lower right')
c.grid(alpha=0.25)

d = ax[1, 1]
pos = np.arange(len(labels))
w = 0.38
d.bar(pos - w / 2, imp_g, w, color=blue, alpha=0.85, label='不纯度重要性')
d.bar(pos + w / 2, perm_g, w, color=orange, alpha=0.85, label='置换重要性')
for i in range(len(labels)):
    d.text(pos[i] - w / 2, imp_g[i] + 0.008, f'{imp_g[i]:.3f}', ha='center', fontsize=8)
    d.text(pos[i] + w / 2, perm_g[i] + 0.008, f'{perm_g[i]:.3f}', ha='center', fontsize=8)
d.set_xticks(pos)
d.set_xticklabels(labels, fontsize=9)
d.set_ylabel('重要性')
d.set_ylim(0, 0.46)
d.set_title('(d) 纯噪声特征也被分到 10.1% 的"重要性"')
d.legend(fontsize=9)
d.grid(alpha=0.25, axis='y')

plt.tight_layout()
plt.savefig('14-决策树与随机森林结果图.png', dpi=150, bbox_inches='tight')
plt.show()
