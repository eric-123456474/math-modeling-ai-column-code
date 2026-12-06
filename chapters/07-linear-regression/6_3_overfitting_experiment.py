# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 07 篇
《线性回归与正则化：从最小二乘到岭回归、LASSO》 — 6.3 步骤 2：过拟合实验——30 个噪声特征摧毁最小二乘

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LassoCV, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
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

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

# 加 30 列纯噪声特征（与房价无关），制造"特征数逼近样本数"的过拟合条件
rng2 = np.random.default_rng(0)
noise_tr = rng2.normal(0, 1, (X_tr.shape[0], 30))
noise_te = rng2.normal(0, 1, (X_te.shape[0], 30))
X_tr34 = np.column_stack([X_tr, noise_tr])   # 训练集：35样本 × 34特征
X_te34 = np.column_stack([X_te, noise_te])

def report(name, mdl, Xtr, Xte):
    mse_tr = mean_squared_error(y_tr, mdl.predict(Xtr))
    mse_te = mean_squared_error(y_te, mdl.predict(Xte))
    r2_te = r2_score(y_te, mdl.predict(Xte))
    print(f'{name:22s} 训练MSE={mse_tr:8.2f}  测试MSE={mse_te:9.2f}  测试R2={r2_te:7.3f}')

print('===== 过拟合实验：4特征 vs 34特征(4真实+30噪声) =====')
ols4 = LinearRegression().fit(X_tr, y_tr)
report('OLS(4特征)', ols4, X_tr, X_te)
ols34 = LinearRegression().fit(X_tr34, y_tr)
report('OLS(34特征)', ols34, X_tr34, X_te34)
print('OLS(34特征) 噪声系数绝对值最大 = %.3f' % np.abs(ols34.coef_[4:]).max())

print('\n===== Ridge（34特征，标准化后，不同 alpha） =====')
sc = StandardScaler().fit(X_tr34)               # 正则化前必须标准化(见5.8节)
X_tr34s, X_te34s = sc.transform(X_tr34), sc.transform(X_te34)
for a in [0.1, 1, 10, 100]:
    report(f'Ridge(alpha={a})', Ridge(alpha=a).fit(X_tr34s, y_tr), X_tr34s, X_te34s)
ridge10 = Ridge(alpha=10).fit(X_tr34s, y_tr)
print('Ridge(alpha=10) 噪声系数绝对值之和 = %.3f' % np.abs(ridge10.coef_[4:]).sum())

print('\n===== LASSO 与交叉验证 =====')
las = Lasso(alpha=1.0).fit(X_tr34s, y_tr)
report('Lasso(alpha=1)', las, X_tr34s, X_te34s)
print('Lasso(alpha=1) 非零系数个数 =', np.sum(las.coef_ != 0), '/ 34')
lascv = LassoCV(cv=5, random_state=42).fit(X_tr34s, y_tr)
print('LassoCV 最优 alpha = %.4f' % lascv.alpha_)
report('Lasso(CV选alpha)', lascv, X_tr34s, X_te34s)
print('Lasso(CV) 非零系数个数 =', np.sum(lascv.coef_ != 0), '/ 34')
print('Lasso(CV) 前4系数 [面积 房龄 距地铁 学区] =', np.round(lascv.coef_[:4], 3))

rcv = RidgeCV(alphas=np.logspace(-2, 3, 100)).fit(X_tr34s, y_tr)
print('\nRidgeCV 最优 alpha = %.4f' % rcv.alpha_)
report('Ridge(CV选alpha)', rcv, X_tr34s, X_te34s)
