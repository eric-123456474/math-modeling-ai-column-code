# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 16 篇
《神经网络与反向传播：从感知机到多层网络》 — 6.4 宽度与激活：多少单元才够

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

X, y = make_moons(n_samples=400, noise=0.20, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      random_state=0, stratify=y)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

print(f"{'隐层宽度':>6} | {'sigmoid':>8} | {'tanh':>8} | {'relu':>8}   （3 个随机种子取均值）")
for h in [1, 2, 4, 8, 16, 32]:
    row = []
    for act in ['logistic', 'tanh', 'relu']:       # sklearn 用 logistic 表示 sigmoid
        acc = []
        for s in range(3):
            m = MLPClassifier(hidden_layer_sizes=(h,), activation=act, solver='adam',
                              max_iter=2000, random_state=s).fit(Xtr, ytr)
            acc.append(accuracy_score(yte, m.predict(Xte)))
        row.append(np.mean(acc))
    print(f'{h:>6} | {row[0]:>8.4f} | {row[1]:>8.4f} | {row[2]:>8.4f}')
