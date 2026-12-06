# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 15 篇
《支持向量机：最大间隔、对偶与核技巧》 — 6.3 核技巧：直线弯成圆

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X, y = make_circles(n_samples=400, factor=0.35, noise=0.10, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print(f'样本: {X.shape}; 内圈半径 0.35，噪声 0.10')

print(f"\n{'核':>16} | {'训练准确率':>9} | {'测试准确率':>9} | {'SV数':>5}")
for name, kw in [('线性', dict(kernel='linear', C=1.0)),
                 ('多项式 d=2', dict(kernel='poly', degree=2, C=1.0, gamma='scale')),
                 ('RBF gamma=1', dict(kernel='rbf', C=1.0, gamma=1.0)),
                 ('RBF gamma=5', dict(kernel='rbf', C=1.0, gamma=5.0)),
                 ('RBF gamma=20', dict(kernel='rbf', C=1.0, gamma=20.0))]:
    m = SVC(**kw).fit(Xtr, ytr)
    print(f'{name:>16} | {accuracy_score(ytr, m.predict(Xtr)):>9.4f} | '
          f'{accuracy_score(yte, m.predict(Xte)):>9.4f} | {m.n_support_.sum():>5}')

print(f"\n{'gamma':>7} | {'训练':>7} | {'测试':>7} | {'SV数':>5}")
for g in [0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]:
    m = SVC(kernel='rbf', C=1.0, gamma=g).fit(Xtr, ytr)
    print(f'{g:>7} | {accuracy_score(ytr, m.predict(Xtr)):>7.4f} | '
          f'{accuracy_score(yte, m.predict(Xte)):>7.4f} | {m.n_support_.sum():>5}')
