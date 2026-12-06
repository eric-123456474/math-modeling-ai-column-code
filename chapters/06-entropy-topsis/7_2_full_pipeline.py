# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 06 篇
《熵权法与TOPSIS：数据驱动的客观评价》 — 7.2 完整代码（可直接复制运行）

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ============ 数据 ============
cities = ['北京', '上海', '深圳', '杭州', '广州']
# X1 AI企业数(家,+) X2 专利授权(件,+) X3 从业人员(万人,+) X4 生活成本指数(-)
X = np.array([
    [2200, 18000, 38, 95],
    [1900, 15000, 32, 92],
    [2100, 16500, 30, 88],
    [1200,  9000, 18, 75],
    [ 900,  6500, 15, 78],
], dtype=float)
types = ['+', '+', '+', '-']

# ============ 第一步：熵权法 ============
# 1.1 极差标准化到 [0,1]
Z = np.zeros_like(X)
for j in range(X.shape[1]):
    mn, mx = X[:, j].min(), X[:, j].max()
    Z[:, j] = (X[:, j] - mn) / (mx - mn) if types[j] == '+' \
              else (mx - X[:, j]) / (mx - mn)
print('标准化矩阵 Z ='); print(Z)

# 1.2 计算比重
P = Z / Z.sum(axis=0)
print('\n比重矩阵 P ='); print(P)

# 1.3 信息熵（约定 0*ln0 = 0，errstate 屏蔽 log(0) 告警）
n = X.shape[0]
with np.errstate(divide='ignore', invalid='ignore'):
    PlnP = np.where(P > 0, P * np.log(P), 0.0)
E = -1 / np.log(n) * PlnP.sum(axis=0)
D = 1 - E                      # 差异系数
W = D / D.sum()                # 熵权
print('\n信息熵 e =', E)
print('差异系数 d =', D)
print('熵权 w =', W)

# ============ 第二步：TOPSIS ============
# 2.1 指标正向化（极小型 -> max-x），在原始量纲上进行
A = X.copy()
for j in range(X.shape[1]):
    if types[j] == '-':
        A[:, j] = X[:, j].max() - X[:, j]
# 2.2 向量标准化
N = A / np.sqrt((A ** 2).sum(axis=0))
print('\n向量标准化矩阵 N ='); print(N)
# 2.3 加权标准化矩阵
V = N * W
# 2.4 正/负理想解
V_pos = V.max(axis=0)
V_neg = V.min(axis=0)
print('\n正理想解 V+ =', V_pos)
print('负理想解 V- =', V_neg)
# 2.5 距离与相对接近度
D_pos = np.sqrt(((V - V_pos) ** 2).sum(axis=1))
D_neg = np.sqrt(((V - V_neg) ** 2).sum(axis=1))
C = D_neg / (D_pos + D_neg)
print('\n各城市 D+ =', D_pos)
print('各城市 D- =', D_neg)
print('相对接近度 C =', C)
order = np.argsort(-C)
print('排序：' + ' > '.join(f'{cities[i]}({C[i]:.4f})' for i in order))
