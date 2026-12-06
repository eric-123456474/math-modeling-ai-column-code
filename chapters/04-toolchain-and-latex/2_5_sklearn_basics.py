# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 2.5 scikit-learn：机器学习入门库

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：原文为 API 速查片段，文件内已补最小可运行数据（见下方注释），正文代码未改动。
"""

# ---------------------------------------------------------------
# 仓库补充：以下 4 行为运行本片段所需的前置数据
# ---------------------------------------------------------------
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(120, 4))
y = (X[:, 0] * 1.5 - X[:, 1] * 0.8 + rng.normal(0, 0.3, 120) > 0).astype(int)

# ---------------------------------------------------------------
# 以下为文章原文代码
# ---------------------------------------------------------------

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. 线性回归（房价预测、能耗预测）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print('R2:', r2_score(y_test, y_pred))
print('系数:', model.coef_, '截距:', model.intercept_)

# 2. KMeans 聚类（客户分群、区域划分）
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X)
centers = kmeans.cluster_centers_

# 3. PCA 降维（评价类降维、数据可视化）
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
print('解释方差比:', pca.explained_variance_ratio_)

# 4. 逻辑回归（二分类：信用违约、是否患病）
clf = LogisticRegression()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
