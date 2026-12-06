# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 13 篇
《PCA主成分分析：从特征值分解到自编码器》 — 6.3 PCA 降噪：为什么测试误差会先降后升？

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
pca = PCA().fit(X_train)

rng = np.random.default_rng(123)
sigma = 3.0
X_noisy = X_test + rng.normal(0, sigma, X_test.shape)
noise_mse = np.mean((X_noisy - X_test) ** 2)

print(f'高斯噪声标准差: {sigma:.1f}; 加噪图像MSE: {noise_mse:.4f}')
print(f"{'k':>3} | {'含噪图像重构MSE':>14} | {'干净图像投影MSE':>14}")
noisy_errors, clean_errors = [], []
for k in range(1, 65):
    W = pca.components_[:k]
    noisy_rec = (X_noisy - pca.mean_) @ W.T @ W + pca.mean_
    clean_rec = (X_test - pca.mean_) @ W.T @ W + pca.mean_
    noisy_errors.append(np.mean((noisy_rec - X_test) ** 2))
    clean_errors.append(np.mean((clean_rec - X_test) ** 2))
for k in [1, 5, 10, 20, 30, 40, 64]:
    print(f'{k:>3} | {noisy_errors[k - 1]:>14.4f} | {clean_errors[k - 1]:>14.4f}')
best_k = int(np.argmin(noisy_errors) + 1)
print(f'最优 k={best_k}; 降噪后MSE={noisy_errors[best_k - 1]:.4f}; '
      f'相对加噪图像下降={(1 - noisy_errors[best_k - 1] / noise_mse) * 100:.1f}%')
