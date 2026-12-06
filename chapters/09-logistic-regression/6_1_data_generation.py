# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 09 篇
《逻辑回归与信用违约预测：从S曲线到分类器》 — 6.1 数据生成与划分

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

rng = np.random.default_rng(2024)
n = 800
income = np.clip(rng.normal(25, 8, n), 6, 60)    # 年收入(万元)
dti = np.clip(rng.normal(45, 15, n), 5, 95)      # 负债收入比(%)
overdue = np.clip(rng.poisson(1.2, n), 0, 5)     # 历史逾期次数

# 真实的数据生成机制（建模时未知，这里只为造出有规律的样本）
# 注：overdue 未除标准差，仅为生成数据方便；建模时仍会统一标准化
z_true = -1.2*(income-25)/8 + 0.7*(dti-45)/15 + 1.1*(overdue-1.2) - 1.0
p_true = 1/(1+np.exp(-z_true))
y = rng.binomial(1, p_true)                      # 按概率抽样得到标签

X = np.column_stack([income, dti, overdue])
print("违约率:", round(y.mean(), 4), "违约数:", y.sum())
print("前5行 [收入, 负债比, 逾期, 标签]:")
print(np.column_stack([income[:5], dti[:5], overdue[:5], y[:5]]).round(2))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)   # stratify 保证分层抽样
print("训练集:", X_tr.shape, "违约", y_tr.sum(),
      "| 测试集:", X_te.shape, "违约", y_te.sum())

sc = StandardScaler().fit(X_tr)                  # 只用训练集拟合均值方差
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
