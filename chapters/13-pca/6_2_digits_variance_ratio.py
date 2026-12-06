# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 13 篇
《PCA主成分分析：从特征值分解到自编码器》 — 6.2 64 维手写数字：累计方差贡献率选 $k$

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

pca = PCA().fit(X_train)                    # 只拟合训练集，避免数据泄漏
cum = np.cumsum(pca.explained_variance_ratio_)
k90 = int(np.argmax(cum >= 0.90) + 1)
k95 = int(np.argmax(cum >= 0.95) + 1)
k99 = int(np.argmax(cum >= 0.99) + 1)

print(f'数据形状: {X.shape}; 训练集: {X_train.shape}; 测试集: {X_test.shape}')
print(f'达到90%/95%/99%累计方差所需维数: {k90}/{k95}/{k99}')
print(f"{'k':>3} | {'累计方差贡献率':>12}")
for k in [1, 2, 5, 10, 20, 30, 40, 64]:
    print(f'{k:>3} | {cum[k - 1]:>12.4f}')
