# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 2.6 PyTorch：深度学习框架

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import torch
import torch.nn as nn

# 1. 张量（类似 NumPy 数组）
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(x @ x.T)  # 矩阵乘法

# 2. 自动微分（梯度下降的核心）
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)  # dy/dx = 2x = 4

# 3. 简单神经网络
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()
