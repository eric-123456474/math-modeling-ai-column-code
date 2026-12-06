# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 06 篇
《熵权法与TOPSIS：数据驱动的客观评价》 — 7.4 结果解读：杭州为什么是第一？

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

cities = ['北京', '上海', '深圳', '杭州', '广州']
X = np.array([
    [2200, 18000, 38, 95],
    [1900, 15000, 32, 92],
    [2100, 16500, 30, 88],
    [1200,  9000, 18, 75],
    [ 900,  6500, 15, 78],
], dtype=float)
types = ['+', '+', '+', '-']

# 客观权重（熵权法）
Z = np.zeros_like(X)
for j in range(4):
    mn, mx = X[:, j].min(), X[:, j].max()
    Z[:, j] = (X[:, j]-mn)/(mx-mn) if types[j] == '+' else (mx-X[:, j])/(mx-mn)
P = Z / Z.sum(axis=0)
with np.errstate(divide='ignore', invalid='ignore'):
    PlnP = np.where(P > 0, P*np.log(P), 0.0)
d = 1 + 1/np.log(5)*PlnP.sum(axis=0)   # 即 1 - e
w_ent = d / d.sum()

# 主观权重（AHP 特征向量法）
M = np.array([[1,2,3,5],[1/2,1,2,4],[1/3,1/2,1,3],[1/5,1/4,1/3,1]])
ev, ew = np.linalg.eig(M)
mi = np.argmax(ev.real)
w_ahp = ew[:, mi].real
w_ahp = w_ahp * np.sign(w_ahp.sum())
w_ahp = w_ahp / w_ahp.sum()
CR = ((ev[mi].real - 4)/3) / 0.89
print(f'AHP主观权重 = {w_ahp}，CR = {CR:.4f}')
print(f'熵权客观权重 = {w_ent}')

# TOPSIS：正向化 + 向量标准化
A = X.copy()
A[:, 3] = X[:, 3].max() - X[:, 3]
N = A / np.sqrt((A**2).sum(axis=0))

def topsis_rank(w):
    V = N * w
    dp = np.sqrt(((V - V.max(axis=0))**2).sum(axis=1))  # 到正理想解
    dn = np.sqrt(((V - V.min(axis=0))**2).sum(axis=1))  # 到负理想解
    C = dn / (dp + dn)
    return C, np.argsort(-C)

alpha = 0.5
w_combo = alpha*w_ahp + (1-alpha)*w_ent
print(f'\n组合权重(alpha={alpha}) = {w_combo}')
C, order = topsis_rank(w_combo)
print('组合赋权排序：' + ' > '.join(f'{cities[i]}({C[i]:.4f})' for i in order))

print('\n不同 alpha 的灵敏度：')
for a in [0, 0.3, 0.5, 0.7, 1.0]:
    C, order = topsis_rank(a*w_ahp + (1-a)*w_ent)
    print(f'alpha={a}: ' + ' > '.join(f'{cities[i]}({C[i]:.3f})' for i in order))
