# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 09 篇
《逻辑回归与信用违约预测：从S曲线到分类器》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---- 数据段（与 6.1 节相同）----
rng = np.random.default_rng(2024)
n = 800
income = np.clip(rng.normal(25, 8, n), 6, 60)
dti = np.clip(rng.normal(45, 15, n), 5, 95)
overdue = np.clip(rng.poisson(1.2, n), 0, 5)
z_true = -1.2*(income-25)/8 + 0.7*(dti-45)/15 + 1.1*(overdue-1.2) - 1.0
y = rng.binomial(1, 1/(1+np.exp(-z_true)))

# 为了能画在平面上，只用两个特征：收入 + 负债比
X2 = np.column_stack([income, dti])
X_tr, X_te, y_tr, y_te = train_test_split(
    X2, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
sk = LogisticRegression(C=np.inf, max_iter=1000).fit(sc.transform(X_tr), y_tr)
p_te = sk.predict_proba(sc.transform(X_te))[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# 左图：散点 + 决策边界
ax = axes[0]
ax.scatter(income[y == 0], dti[y == 0], s=22, c="#4C78A8", alpha=0.65, label="未违约 (y=0)")
ax.scatter(income[y == 1], dti[y == 1], s=22, c="#E45756", alpha=0.7, label="违约 (y=1)")

w, b = sk.coef_[0], sk.intercept_[0]
xs = np.linspace(6, 60, 200)
# 由 b + w1*(x1-μ1)/σ1 + w2*(x2-μ2)/σ2 = 0 反解 x2
ys = sc.mean_[1] - sc.scale_[1]/w[1] * (b + w[0]*(xs - sc.mean_[0])/sc.scale_[0])
ax.plot(xs, ys, color="#2E7D5B", lw=2.2, label="决策边界 p=0.5")
ax.set_xlabel("年收入（万元）")
ax.set_ylabel("负债收入比（%）")
ax.set_title("(a) 二维决策边界：一条直线分开两类")
ax.set_xlim(5, 62)
ax.set_ylim(0, 100)
ax.legend(loc="upper right", fontsize=9, frameon=True)

# 右图：ROC 曲线
ax = axes[1]
fpr, tpr, _ = roc_curve(y_te, p_te)
ax.plot(fpr, tpr, color="#2E7D5B", lw=2.2, label=f"ROC (AUC = {auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1.2, label="随机猜测 (AUC = 0.5)")
ax.set_xlabel("假正率 FPR")
ax.set_ylabel("真正率 TPR（召回率）")
ax.set_title("(b) ROC 曲线：阈值扫描的全景")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()
