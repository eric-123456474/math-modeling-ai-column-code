# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 14 篇
《决策树与随机森林：从单树到集成》 — 6.4 特征重要性：两种口径，两种偏差

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.inspection import permutation_importance

# ---- 实验一：给 iris 追加 5 个纯噪声特征 ----
Xi, yi = load_iris(return_X_y=True)
rng = np.random.default_rng(0)
Xn = rng.uniform(0, 1, (len(yi), 5))              # 与标签完全无关的随机特征
Xa = np.hstack([Xi, Xn])
names = ['花萼长', '花萼宽', '花瓣长', '花瓣宽'] + [f'噪声{i}' for i in range(1, 6)]
Xtr, Xte, ytr, yte = train_test_split(Xa, yi, test_size=0.3, random_state=0, stratify=yi)
rf = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1).fit(Xtr, ytr)
imp = rf.feature_importances_
perm = permutation_importance(rf, Xte, yte, n_repeats=30, random_state=0, n_jobs=-1)

print(f'iris+噪声 测试准确率: {accuracy_score(yte, rf.predict(Xte)):.4f}')
print(f"{'特征':>6} | {'不纯度':>8} | {'置换':>8}")
for i in np.argsort(imp)[::-1]:
    print(f'{names[i]:>6} | {imp[i]:>8.4f} | {perm.importances_mean[i]:>8.4f}')
print(f'5 个噪声特征不纯度重要性合计: {imp[4:].sum():.4f}（占 {imp[4:].sum():.1%}）')

# ---- 实验二：高度相关特征下，置换重要性被稀释 ----
Xb, yb = load_breast_cancer(return_X_y=True)
fn = load_breast_cancer().feature_names
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xb, yb, test_size=0.25, random_state=42, stratify=yb)
rf2 = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(Xtr2, ytr2)
imp2 = rf2.feature_importances_
perm2 = permutation_importance(rf2, Xte2, yte2, n_repeats=20, random_state=0, n_jobs=-1)

print(f"\n{'特征':>22} | {'不纯度':>8} | {'置换':>8}")
for i in np.argsort(imp2)[::-1][:4]:
    print(f'{fn[i]:>22} | {imp2[i]:>8.4f} | {perm2.importances_mean[i]:>8.4f}')
corr = np.corrcoef(Xtr2.T)
print(f'mean radius 与 worst radius 相关系数: {corr[0, 20]:.4f}')
