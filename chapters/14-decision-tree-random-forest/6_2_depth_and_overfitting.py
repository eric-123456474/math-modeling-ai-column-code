# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 14 篇
《决策树与随机森林：从单树到集成》 — 6.2 深度与过拟合：训练集满分，测试集回落

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(f'样本: {X.shape}; 训练/测试: {len(ytr)}/{len(yte)}')

print(f"{'max_depth':>9} | {'训练准确率':>9} | {'测试准确率':>9} | {'叶子数':>6}")
for d in [1, 2, 3, 4, 5, 6, 8, 10, 12, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr)
    tr = accuracy_score(ytr, t.predict(Xtr))
    te = accuracy_score(yte, t.predict(Xte))
    print(f'{str(d):>9} | {tr:>9.4f} | {te:>9.4f} | {t.get_n_leaves():>6}')

print('\n代价复杂度剪枝（ccp_alpha 越大，树被剪得越短）')
full = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
path = full.cost_complexity_pruning_path(Xtr, ytr)
print(f"{'ccp_alpha':>10} | {'叶子数':>5} | {'训练':>7} | {'测试':>7}")
rows, seen = [], set()
for a in np.unique(np.round(path.ccp_alphas, 6)):
    if a == 0:
        continue
    t = DecisionTreeClassifier(ccp_alpha=a, random_state=0).fit(Xtr, ytr)
    if t.get_n_leaves() in seen:            # 叶子数相同的相邻 alpha 只留第一个
        continue
    seen.add(t.get_n_leaves())
    tr, te = accuracy_score(ytr, t.predict(Xtr)), accuracy_score(yte, t.predict(Xte))
    rows.append((a, t.get_n_leaves(), tr, te))
    print(f'{a:>10.6f} | {t.get_n_leaves():>5} | {tr:>7.4f} | {te:>7.4f}')
best = max(rows, key=lambda r: r[3])
print(f'剪枝最优: alpha={best[0]:.6f}, 叶子={best[1]}, 测试={best[3]:.4f}')
print(f'完整树: 叶子={full.get_n_leaves()}, 测试={accuracy_score(yte, full.predict(Xte)):.4f}')
