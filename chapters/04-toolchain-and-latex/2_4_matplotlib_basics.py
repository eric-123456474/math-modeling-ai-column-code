# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 2.4 Matplotlib：画图工具

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：原文为 API 速查片段，文件内已补最小可运行数据（见下方注释），正文代码未改动。
"""

# ---------------------------------------------------------------
# 仓库补充：以下 7 行为运行本片段所需的前置数据
# ---------------------------------------------------------------
import numpy as np
t = np.linspace(0, 60, 13)
true_data = 400 / (1 + 99 * np.exp(-0.03 * t))
pred_data = true_data * 1.02
x, y1 = np.arange(5), np.array([3, 5, 4, 7, 6])
categories, values = ['A', 'B', 'C', 'D'], [12, 9, 15, 7]
X, Y = np.meshgrid(np.linspace(-3, 3, 40), np.linspace(-3, 3, 40))
Z = np.sin(np.hypot(X, Y))

# ---------------------------------------------------------------
# 以下为文章原文代码
# ---------------------------------------------------------------

import matplotlib.pyplot as plt

# 中文显示必备
plt.rcParams['font.sans-serif'] = ['SimHei']   # 黑体
plt.rcParams['axes.unicode_minus'] = False     # 负号

# 1. 折线图（预测结果对比）
plt.figure(figsize=(10, 5))
plt.plot(t, true_data, 'k.', label='真实数据')
plt.plot(t, pred_data, 'r-', label='预测曲线')
plt.xlabel('时间'); plt.ylabel('人口（百万）')
plt.title('人口增长预测')
plt.legend(); plt.grid(alpha=0.3)
plt.savefig('prediction.png', dpi=150)
plt.show()

# 2. 子图（多指标对比）
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0, 0].plot(x, y1); axes[0, 0].set_title('指标1')
axes[0, 1].bar(categories, values); axes[0, 1].set_title('指标2')
# ...
plt.tight_layout()

# 3. 3D 图（曲面拟合、空间路径）
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, Z, cmap='viridis')
