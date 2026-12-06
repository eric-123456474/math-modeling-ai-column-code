# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 15 篇
《支持向量机：最大间隔、对偶与核技巧》 — 6.2 软间隔：C 到底在调什么

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X, y = make_classification(n_samples=300, n_features=2, n_redundant=0,
                           n_informative=2, n_clusters_per_class=1,
                           class_sep=0.9, flip_y=0.06, random_state=3)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print(f'样本: {X.shape}; 训练/测试: {len(ytr)}/{len(yte)}（含约 6% 标签翻转，两类重叠）')
print(f"{'C':>8} | {'训练准确率':>9} | {'测试准确率':>9} | {'SV比例':>7} | {'间隔宽度':>8}")
for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
    m = SVC(kernel='linear', C=C).fit(Xtr, ytr)
    margin = 2 / np.linalg.norm(m.coef_[0])
    print(f'{C:>8} | {accuracy_score(ytr, m.predict(Xtr)):>9.4f} | '
          f'{accuracy_score(yte, m.predict(Xte)):>9.4f} | '
          f'{m.n_support_.sum() / len(ytr):>7.1%} | {margin:>8.4f}')
