# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 09 篇
《逻辑回归与信用违约预测：从S曲线到分类器》 — 6.4 阈值敏感性：0.5 不是天经地义

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ---- 数据段与训练（与 6.3 节相同）----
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
                             recall_score, f1_score)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
sk = LogisticRegression(C=np.inf, max_iter=1000).fit(sc.transform(X_tr), y_tr)
p_te = sk.predict_proba(sc.transform(X_te))[:, 1]

print("阈值  精确率  召回率   F1     FN   FP   准确率")
for thr in [0.2, 0.3, 0.4, 0.5, 0.6]:
    pred = (p_te >= thr).astype(int)
    cm = confusion_matrix(y_te, pred)
    print(f"{thr:.1f}   {precision_score(y_te, pred):.4f}  "
          f"{recall_score(y_te, pred):.4f}  {f1_score(y_te, pred):.4f}  "
          f"{cm[1,0]:3d}  {cm[0,1]:3d}   {(pred==y_te).mean():.4f}")
