# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 08 篇
《线性规划与单纯形法：生产调度的最优解》 — 6.4 步骤 3：图解法可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(7.5, 6.5))

x1 = np.linspace(0, 60, 300)
# 三条约束边界
ax.plot(x1, 100 - 2*x1, color='#C44E52', lw=2, label='钢材 $2x_1+x_2\\leq 100$')
ax.plot(x1, 80 - x1,   color='#55A868', lw=2, label='工时 $x_1+x_2\\leq 80$')
ax.plot([40, 40], [0, 20], color='#8172B2', lw=2, label='产能 $x_1\\leq 40$')  # 只画可行域内的有效段

# 可行域多边形（5 个顶点依次连接）
verts = np.array([[0,0],[40,0],[40,20],[20,60],[0,80]])
ax.fill(verts[:,0], verts[:,1], color='#4C72B0', alpha=0.18, label='可行域')

# 目标函数等值线 z = 40x1 + 30x2
for z, ls in [(1600,'--'),(2200,'--'),(2600,'-'),(2800,':')]:
    ax.plot(x1, (z-40*x1)/30, color='#E3A72F', lw=1.5, ls=ls)
    ax.text(2, (z-40*2)/30+1.5, f'z={z}', color='#B8860B', fontsize=9)
ax.plot([], [], color='#E3A72F', lw=1.5, label='目标等值线 $z=40x_1+30x_2$')

# 标注最优顶点
ax.scatter(20, 60, s=120, color='red', zorder=5)
ax.annotate('最优解 (20, 60)\nz = 2600', (20, 60), (24, 68),
            fontsize=11, color='red',
            arrowprops=dict(arrowstyle='->', color='red'))

ax.set_xlim(0, 62); ax.set_ylim(0, 95)
ax.set_xlabel('产品A 产量 $x_1$（件）', fontsize=12)
ax.set_ylabel('产品B 产量 $x_2$（件）', fontsize=12)
ax.set_title('线性规划图解法：可行域与最优顶点', fontsize=13)
ax.legend(loc='upper right', fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
