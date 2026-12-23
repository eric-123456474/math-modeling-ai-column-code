# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 17 篇
《卷积神经网络：局部连接、权值共享与感受野》 — 6.1 手写二维卷积与参数量账本

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.signal import correlate2d


def conv2d(X, K, stride=1, pad=0):
    """二维互相关（深度学习里的"卷积"）：K 不翻转，直接滑窗加权求和"""
    if pad > 0:
        X = np.pad(X, pad, mode='constant')
    kh, kw = K.shape
    oh = (X.shape[0] - kh) // stride + 1
    ow = (X.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            win = X[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(win * K)
    return out


rng = np.random.default_rng(0)
X = rng.normal(size=(6, 6))
K = np.array([[1., 0., -1.],
              [2., 0., -2.],
              [1., 0., -1.]])          # Sobel 竖直边缘算子

mine = conv2d(X, K)
ref = correlate2d(X, K, mode='valid')
print(f'手写卷积输出形状: {mine.shape}')
print(f'手写 vs scipy 最大绝对误差: {np.abs(mine - ref).max():.2e}')
print(f'stride=2, pad=1 时输出形状: {conv2d(X, K, stride=2, pad=1).shape}')

# 参数量：224x224x3 输入，1000 类
fc = 224 * 224 * 3 * 1000 + 1000
cv = 3 * 3 * 3 * 64 + 64
print(f'\n全连接层参数量 (150528 -> 1000): {fc:,}')
print(f'卷积层参数量 (3x3x3 -> 64):      {cv:,}')
print(f'倍数: {fc / cv:,.0f}x')
