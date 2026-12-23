# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 17 篇
《卷积神经网络：局部连接、权值共享与感受野》 — 6.4 digits 上全连接 vs 卷积特征

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


def conv2d(X, K, stride=1, pad=0):
    if pad > 0:
        X = np.pad(X, pad, mode='constant')
    kh, kw = K.shape
    oh = (X.shape[0] - kh) // stride + 1
    ow = (X.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.sum(X[i * stride:i * stride + kh, j * stride:j * stride + kw] * K)
    return out


D = load_digits()
X, y = D.images, D.target                  # (1797, 8, 8)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print(f'样本: {X.shape[0]}，训练/测试: {len(ytr)}/{len(yte)}')

kernels = [np.array([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]]),
           np.array([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]]),
           np.ones((3, 3)) / 9,
           np.array([[0., -1., 0.], [-1., 5., -1.], [0., -1., 0.]])]
for _ in range(4):                          # 再补 4 个随机核，凑 8 通道
    kernels.append(np.random.default_rng(len(kernels)).normal(size=(3, 3)))


def conv_features(images, kernels, pool=2):
    """固定卷积核 + ReLU + 最大池化，输出展平特征"""
    feats = []
    for im in images:
        chans = [np.maximum(conv2d(im, k, pad=1), 0) for k in kernels]
        stack = np.stack(chans)             # (C, 8, 8)
        h = stack.shape[1] // pool
        pooled = stack.reshape(stack.shape[0], h, pool, h, pool).max(axis=(2, 4))
        feats.append(pooled.ravel())
    return np.array(feats)


Ftr, Fte = conv_features(Xtr, kernels), conv_features(Xte, kernels)
print(f'卷积特征维度: {Ftr.shape[1]}（8 通道 x 4 x 4 池化后）')

sc = StandardScaler().fit(Ftr)
Ftr_s, Fte_s = sc.transform(Ftr), sc.transform(Fte)


def run(ntr, seed=0):
    """每类取 ntr 个训练样本，返回 (MLP 准确率, 卷积特征+LR 准确率)"""
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(10):
        cand = np.where(ytr == c)[0]
        idx.extend(rng.choice(cand, size=min(ntr, len(cand)), replace=False))
    idx = np.array(idx)
    mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=2000, random_state=0)
    mlp.fit(Xtr[idx].reshape(len(idx), -1), ytr[idx])
    a_mlp = accuracy_score(yte, mlp.predict(Xte.reshape(len(yte), -1)))
    lr = LogisticRegression(max_iter=2000)
    lr.fit(Ftr_s[idx], ytr[idx])
    a_cnn = accuracy_score(yte, lr.predict(Fte_s))
    return a_mlp, a_cnn


for ntr in [134, 20, 10, 5]:
    a1, a2 = run(ntr)
    print(f'每类 {ntr:3d} 个训练样本 (共 {ntr*10:4d}): MLP={a1:.4f}  CNN特征+LR={a2:.4f}')

p_mlp = 64 * 128 + 128 + 128 * 10 + 10
p_lr = Ftr.shape[1] * 10 + 10
print(f'\nMLP 参数量: {p_mlp:,}；卷积特征 + LR 参数量: {p_lr:,}')
