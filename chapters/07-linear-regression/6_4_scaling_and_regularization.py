# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 07 篇
《线性回归与正则化：从最小二乘到岭回归、LASSO》 — 6.4 步骤 3：单位敏感性实验——为什么正则化前必须标准化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ---- 数据段（与 6.2 节完全相同）----
rng = np.random.default_rng(42)
n = 50
area = rng.uniform(55, 145, n)      # 面积(㎡)
age = rng.uniform(0, 30, n)         # 房龄(年)
metro = rng.uniform(100, 2000, n)   # 距地铁(米)
school = rng.uniform(1, 10, n)      # 学区评分(1-10)
X = np.column_stack([area, age, metro, school])
true_w = np.array([1.1, -1.5, -0.006, 20.0])
y = X @ true_w + 30.0 + rng.normal(0, 12, n)
# 以上 X, y 为上文 6.2 节已生成的数据，此处原样放入，保证本段代码可独立运行

# ---- 数据划分 + 30 列噪声特征（与 6.3 节相同）----
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
rng2 = np.random.default_rng(0)
X_tr34 = np.column_stack([X_tr, rng2.normal(0, 1, (X_tr.shape[0], 30))])
X_te34 = np.column_stack([X_te, rng2.normal(0, 1, (X_te.shape[0], 30))])
sc = StandardScaler().fit(X_tr34)   # 标准化器（只用训练集拟合）

# ---- 单位敏感性实验 ----
X_tr34_km, X_te34_km = X_tr34.copy(), X_te34.copy()
X_tr34_km[:, 2] = X_tr34_km[:, 2] / 1000   # 米 -> 千米（系数应变为原来的1000倍）
X_te34_km[:, 2] = X_te34_km[:, 2] / 1000

r_m  = Ridge(alpha=10).fit(X_tr34, y_tr)      # 未标准化
r_km = Ridge(alpha=10).fit(X_tr34_km, y_tr)
print('未标准化 Ridge(alpha=10) 前4系数 [面积 房龄 距地铁 学区]:')
print('  米制：  ', np.round(r_m.coef_[:4], 4))
print('  千米制：', np.round(r_km.coef_[:4], 4))
print('  [真实效应: 1.1 -1.5 -0.006 20]，千米制下地铁系数应约为 -6 才等价]')

r_ms  = Ridge(alpha=10).fit(sc.transform(X_tr34), y_tr)                    # 标准化（米）
r_kms = Ridge(alpha=10).fit(StandardScaler().fit_transform(X_tr34_km), y_tr)  # 标准化（千米）
print('\n标准化后 Ridge(alpha=10) 前4系数:')
print('  米制：  ', np.round(r_ms.coef_[:4], 4))
print('  千米制：', np.round(r_kms.coef_[:4], 4))
print('  两者最大差异 = %.1e' % np.abs(r_ms.coef_ - r_kms.coef_).max())
