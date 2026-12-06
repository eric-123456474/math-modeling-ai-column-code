# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 07 篇
《线性回归与正则化：从最小二乘到岭回归、LASSO》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import r2_score
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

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

# ---- 划分 + 噪声 + 标准化 + LassoCV（与 6.3 节相同）----
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
rng2 = np.random.default_rng(0)
X_tr34 = np.column_stack([X_tr, rng2.normal(0, 1, (X_tr.shape[0], 30))])
X_te34 = np.column_stack([X_te, rng2.normal(0, 1, (X_te.shape[0], 30))])
sc = StandardScaler().fit(X_tr34)
X_tr34s, X_te34s = sc.transform(X_tr34), sc.transform(X_te34)
lascv = LassoCV(cv=5, random_state=42).fit(X_tr34s, y_tr)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))

# 左图：Lasso(CV) 测试集预测 vs 真实
yhat = lascv.predict(X_te34s)
r2 = r2_score(y_te, yhat)
axes[0].scatter(y_te, yhat, s=55, color='#4C72B0', alpha=0.8)
lims = [min(y_te.min(), yhat.min()) - 20, max(y_te.max(), yhat.max()) + 20]
axes[0].plot(lims, lims, 'r--', lw=1.5, label='y = x（理想预测）')
axes[0].set_xlabel('真实房价（万元）'); axes[0].set_ylabel('预测房价（万元）')
axes[0].set_title(f'LASSO（交叉验证选 α）：测试集 R$^2$ = {r2:.3f}')
axes[0].legend()

# 右图：LASSO 系数收缩路径
alphas = np.logspace(-2, 1.5, 40)
coefs = np.array([Lasso(alpha=a, max_iter=100000).fit(X_tr34s, y_tr).coef_
                  for a in alphas])
axes[1].plot(alphas, coefs[:, 4:], color='lightgray', lw=0.8)   # 30条噪声
for j, c in zip(range(4), ['#4C72B0', '#55A868', '#C44E52', '#8172B2']):
    axes[1].plot(alphas, coefs[:, j], color=c, lw=2.2,
                 label=['面积', '房龄', '距地铁', '学区'][j])
axes[1].set_xscale('log')
axes[1].axvline(lascv.alpha_, color='k', ls=':', lw=1.2)
axes[1].text(lascv.alpha_ * 1.15, 55, f'CV最优 α={lascv.alpha_:.2f}', fontsize=9)
axes[1].set_xlabel('α（对数尺度）'); axes[1].set_ylabel('标准化系数')
axes[1].set_title('LASSO 系数收缩路径：灰线=噪声特征被压为 0')
axes[1].legend(loc='upper right', fontsize=9)

plt.tight_layout()
plt.savefig('linear_regression_result.png', dpi=150)
plt.show()
