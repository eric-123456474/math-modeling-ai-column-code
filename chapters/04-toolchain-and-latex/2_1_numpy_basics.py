# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 2.1 NumPy：数值计算的基石

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np

# 1. 创建数组
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])

# 2. 矩阵运算（线性规划、回归、PCA 都要用）
print(a @ b)              # 矩阵乘法
print(np.linalg.inv(a))   # 求逆
print(np.linalg.eig(a))   # 特征值和特征向量
print(np.linalg.svd(a))   # 奇异值分解

# 3. 随机数（蒙特卡洛的核心）
samples = np.random.normal(0, 1, size=10000)  # 标准正态采样
print(samples.mean())

# 4. 向量化（避免 for 循环，提升速度）
x = np.linspace(0, 10, 1000)
y = np.sin(x) * np.exp(-0.1 * x)  # 直接对数组运算
