# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 2.3 SciPy：科学计算工具箱

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：原文为 API 速查片段，文件内已补最小可运行数据（见下方注释），正文代码未改动。
"""

# ---------------------------------------------------------------
# 仓库补充：以下 4 行为运行本片段所需的前置数据
# ---------------------------------------------------------------
import numpy as np
rng = np.random.default_rng(0)
t_data = np.linspace(0, 60, 25)
y_data = 400 / (1 + 99 * np.exp(-0.03 * t_data)) + rng.normal(0, 7, t_data.size)

# ---------------------------------------------------------------
# 以下为文章原文代码
# ---------------------------------------------------------------

from scipy.optimize import curve_fit, linprog, minimize
from scipy.integrate import odeint

# 1. 曲线拟合（人口模型、参数估计）
def logistic(t, K, r, P0):
    a = (K - P0) / P0
    return K / (1 + a * np.exp(-r * t))

popt, _ = curve_fit(logistic, t_data, y_data, p0=[400, 0.03, 4])
K, r, P0 = popt  # 拟合出的参数

# 2. 线性规划（生产调度、资源分配）
# max z = 3x1 + 5x2
# s.t. x1 <= 4, 2x2 <= 12, 3x1 + 2x2 <= 18
c = [-3, -5]  # linprog 求最小，所以取负
A = [[1, 0], [0, 2], [3, 2]]
b = [4, 12, 18]
res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None), (0, None)])
print(res.x)  # 最优解

# 3. 解微分方程（人口模型、SIR、物理模型）
def dP(P, t, r, K):
    return r * P * (1 - P / K)

t = np.linspace(0, 100, 100)
P = odeint(dP, 4, t, args=(0.03, 400)).ravel()
