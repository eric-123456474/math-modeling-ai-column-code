# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 2.6 PyTorch：深度学习框架

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. Pandas 读数据
df = pd.read_csv('data.csv')

# 2. Pandas 清洗
df = df.dropna()
X = df[['特征1', '特征2']].values
y = df['目标'].values

# 3. scikit-learn 建模
model = LinearRegression()
model.fit(X, y)

# 4. NumPy 计算预测值
X_new = np.array([[1, 2], [3, 4]])
y_pred = model.predict(X_new)

# 5. Matplotlib 画图
plt.scatter(y, model.predict(X), alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('真实值'); plt.ylabel('预测值')
plt.savefig('result.png', dpi=150)

# 6. Pandas 导出结果
pd.DataFrame({'真实': y, '预测': model.predict(X)}).to_csv('result.csv', index=False)
