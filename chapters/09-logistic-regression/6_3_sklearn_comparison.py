# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 09 篇
《逻辑回归与信用违约预测：从S曲线到分类器》 — 6.3 与 sklearn 对照，并计算分类指标

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ---- 数据段（与 6.1 节相同）----
rng = np.random.default_rng(2024)
n = 800
income = np.clip(rng.normal(25, 8, n), 6, 60)
dti = np.clip(rng.normal(45, 15, n), 5, 95)
overdue = np.clip(rng.poisson(1.2, n), 0, 5)
z_true = -1.2*(income-25)/8 + 0.7*(dti-45)/15 + 1.1*(overdue-1.2) - 1.0
y = rng.binomial(1, 1/(1+np.exp(-z_true)))
X = np.column_stack([income, dti, overdue])

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

# sklearn 求解（C=np.inf 表示不加正则，和 6.2 节手写版对齐）
sk = LogisticRegression(C=np.inf, max_iter=1000).fit(X_tr_s, y_tr)
print("sklearn 标准化系数:", sk.coef_)
print("sklearn 截距:", sk.intercept_)

p_te = sk.predict_proba(X_te_s)[:, 1]          # 测试集违约概率
pred = (p_te >= 0.5).astype(int)               # 阈值 0.5 转成类别

cm = confusion_matrix(y_te, pred)
print("\n混淆矩阵 [[TN FP],[FN TP]]:\n", cm)
print("准确率 %.4f" % (pred == y_te).mean())
print("精确率 %.4f" % precision_score(y_te, pred))
print("召回率 %.4f" % recall_score(y_te, pred))
print("F1     %.4f" % f1_score(y_te, pred))
print("AUC    %.4f" % roc_auc_score(y_te, p_te))
