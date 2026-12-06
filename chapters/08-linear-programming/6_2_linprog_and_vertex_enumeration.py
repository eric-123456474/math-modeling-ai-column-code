# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 08 篇
《线性规划与单纯形法：生产调度的最优解》 — 6.2 步骤 1：`linprog` 求解 + 顶点枚举验证

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import itertools
from scipy.optimize import linprog

# ---- 模型参数 ----
# max z = 40*x1 + 30*x2
# s.t.  2*x1 + x2 <= 100   (钢材)
#        x1 + x2 <= 80     (工时)
#        x1      <= 40     (产能)
#        x1, x2 >= 0
c = np.array([-40.0, -30.0])          # linprog 求最小值，目标取负
A = np.array([[2.0, 1.0],
              [1.0, 1.0],
              [1.0, 0.0]])
b = np.array([100.0, 80.0, 40.0])

res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None), (0, None)], method='highs')
print('求解状态：', res.message)
print('最优产量 x* =', res.x)
print('最大利润 z* = %.0f' % (-res.fun))

# ---- 顶点枚举验证（几何直观）----
lines = [(2, 1, 100), (1, 1, 80), (1, 0, 40), (1, 0, 0), (0, 1, 0)]
verts = set()
for (a1, b1, r1), (a2, b2, r2) in itertools.combinations(lines, 2):
    M = np.array([[a1, b1], [a2, b2]])
    if abs(np.linalg.det(M)) < 1e-9:      # 两线平行，无交点
        continue
    p = np.linalg.solve(M, [r1, r2])      # 求两线交点
    if p[0] >= -1e-9 and p[1] >= -1e-9 and \
       all(a*p[0] + bb*p[1] <= r + 1e-9 for a, bb, r in lines[:3]):
        verts.add((round(float(p[0]), 4), round(float(p[1]), 4)))   # 筛选可行顶点

print('\n可行域顶点枚举（按利润排序）：')
for v in sorted(verts, key=lambda t: 40*t[0]+30*t[1], reverse=True):
    print('  (%2.0f, %2.0f)  z = %5.0f' % (v[0], v[1], 40*v[0]+30*v[1]))
