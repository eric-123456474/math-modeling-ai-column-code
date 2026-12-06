# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 06 篇
《熵权法与TOPSIS：数据驱动的客观评价》 — 7.3 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

cities = ['北京', '上海', '深圳', '杭州', '广州']
weights = [0.2243, 0.2273, 0.2609, 0.2875]      # 熵权法结果
scores = [0.4138, 0.3869, 0.4976, 0.6364, 0.5408]  # TOPSIS 相对接近度

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].bar(['AI企业数', '专利授权', '从业人员', '生活成本'], weights, color='#4C72B0')
axes[0].set_title('熵权法：各指标权重')
axes[0].set_ylabel('权重')
for i, v in enumerate(weights):
    axes[0].text(i, v + 0.005, f'{v:.3f}', ha='center')

order = np.argsort(scores)  # 升序，让第一名显示在最上方
axes[1].barh([cities[i] for i in order], [scores[i] for i in order], color='#55A868')
axes[1].set_title('TOPSIS：城市 AI 发展指数排序')
axes[1].set_xlabel('相对接近度 C')
axes[1].set_xlim(0, 0.75)
for i, idx in enumerate(order):
    axes[1].text(scores[idx] + 0.01, i, f'{scores[idx]:.3f}', va='center')

plt.tight_layout()
plt.savefig('entropy_topsis.png', dpi=150)
plt.show()
