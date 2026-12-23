# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 17 篇
《卷积神经网络：局部连接、权值共享与感受野》 — 6.2 边缘检测与平移等变

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.signal import correlate2d
from sklearn.datasets import load_digits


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
img = D.images[0]                       # 8x8，数字 0
print(f'图像尺寸: {img.shape}，灰度范围: [{img.min():.0f}, {img.max():.0f}]')

kernels = {
    'sobel_x': np.array([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]]),
    'sobel_y': np.array([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]]),
    'blur': np.ones((3, 3)) / 9,
    'sharpen': np.array([[0., -1., 0.], [-1., 5., -1.], [0., -1., 0.]]),
}
for name, k in kernels.items():
    f = conv2d(img, k, pad=1)
    pos = tuple(int(v) for v in np.unravel_index(f.argmax(), f.shape))
    print(f'{name:8s} 响应: mean={f.mean():7.3f}  max={f.max():6.1f}  argmax={pos}')

# 平移等变：循环边界下，输入平移多少，输出就平移多少
g = kernels['sobel_x']
F0 = correlate2d(img, g, mode='same', boundary='wrap')
shift = (2, 1)                          # 下移 2，右移 1
Fs = correlate2d(np.roll(img, shift, axis=(0, 1)), g, mode='same', boundary='wrap')
p0 = tuple(int(v) for v in np.unravel_index(np.abs(F0).argmax(), F0.shape))
ps = tuple(int(v) for v in np.unravel_index(np.abs(Fs).argmax(), Fs.shape))
print(f'\n原图峰值位置: {p0}，平移 {shift} 后峰值: {ps}')
print(f'峰值位移: {(ps[0] - p0[0], ps[1] - p0[1])}')
print(f'输出是否等于平移后的原输出: {np.allclose(Fs, np.roll(F0, shift, axis=(0, 1)))}')
