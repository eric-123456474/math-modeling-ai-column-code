# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 07 篇
《线性回归与正则化：从最小二乘到岭回归、LASSO》 — 6.2 步骤 1：最小二乘求解（手写正规方程 + sklearn 验证）

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

rng = np.random.default_rng(42)
n = 50
# 4个特征：面积(㎡) 房龄(年) 距地铁(米) 学区评分(1-10)
area = rng.uniform(55, 145, n)
age = rng.uniform(0, 30, n)
metro = rng.uniform(100, 2000, n)
school = rng.uniform(1, 10, n)
X = np.column_stack([area, age, metro, school])

# 真实关系（模拟设定）：
# 总价(万元) = 1.1*面积 - 1.5*房龄 - 0.006*距地铁 + 20*学区 + 30 + 噪声
true_w = np.array([1.1, -1.5, -0.006, 20.0])
b0 = 30.0
y = X @ true_w + b0 + rng.normal(0, 12, n)
print('y 前5个：', np.round(y[:5], 2))

# ---- 手写最小二乘（正规方程）----
X1 = np.column_stack([np.ones(n), X])       # 加一列1对应截距
beta = np.linalg.inv(X1.T @ X1) @ X1.T @ y  # (X'X)^(-1) X'y
print('手写正规方程 [b0, w1..w4] =', beta)

# ---- sklearn 验证 ----
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

model = LinearRegression().fit(X, y)
print('sklearn 截距 b0 = %.4f' % model.intercept_)
print('sklearn 系数 w  =', np.round(model.coef_, 4))
print('真实 w =', true_w, ' 真实 b0 =', b0)

yhat = model.predict(X)
print('训练集 R2 = %.4f' % r2_score(y, yhat))
print('训练集 RMSE = %.4f' % np.sqrt(mean_squared_error(y, yhat)))
