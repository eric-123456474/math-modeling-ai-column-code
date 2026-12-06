# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 08 篇
《线性规划与单纯形法：生产调度的最优解》 — 6.3 步骤 2：影子价格与灵敏度分析

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.optimize import linprog

# ---- 模型参数（同上）----
c = np.array([-40.0, -30.0])
A = np.array([[2.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
b = np.array([100.0, 80.0, 40.0])
res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None), (0, None)], method='highs')

# ---- 影子价格（对偶变量）----
# scipy 对 <= 约束返回非正值（因为内部是极小化问题），取负即得物理意义上的影子价格
print('影子价格 y = [%.0f, %.0f, %.0f]  [钢材, 工时, 产能]'
      % tuple(-res.ineqlin.marginals))

# ---- 灵敏度分析：逐个资源 +10，看利润增量 ----
print('\n灵敏度分析（每种资源单独 +10 单位）：')
z0 = -res.fun
for name, idx in [('钢材', 0), ('工时', 1), ('产能', 2)]:
    b2 = b.copy(); b2[idx] += 10
    r2 = linprog(c, A_ub=A, b_ub=b2, bounds=[(0, None), (0, None)], method='highs')
    print('  %s %3d -> %3d : 利润 %.0f -> %.0f (增量 %+.0f, 每单位 %+.1f 元)'
          % (name, b[idx], b2[idx], z0, -r2.fun, -r2.fun - z0, (-r2.fun - z0)/10))
