# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 14 篇
《决策树与随机森林：从单树到集成》 — 6.1 手写 CART：基尼 + 递归分裂

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X, y = make_moons(n_samples=400, noise=0.25, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

def gini(y):
    """基尼不纯度：1 - Σ p_k^2"""
    if len(y) == 0:
        return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    return 1.0 - np.sum(p ** 2)

def best_split(X, y):
    """穷举所有特征与候选阈值，返回加权基尼最小的 (特征, 阈值, 基尼)"""
    best = (None, None, gini(y))
    for f in range(X.shape[1]):
        vals = np.unique(X[:, f])
        for t in (vals[:-1] + vals[1:]) / 2:      # 相邻取值中点作候选阈值
            mask = X[:, f] <= t
            if mask.all() or (~mask).all():
                continue
            w = mask.mean()
            g = w * gini(y[mask]) + (1 - w) * gini(y[~mask])
            if g < best[2] - 1e-12:
                best = (f, t, g)
    return best

def build_tree(X, y, depth=0, max_depth=4, min_samples=5):
    """节点为 ('node', 特征, 阈值, 左, 右)，叶子为 ('leaf', 类别, 样本数)"""
    majority = int(np.bincount(y, minlength=2).argmax())
    if depth >= max_depth or len(y) < 2 * min_samples or gini(y) < 1e-9:
        return ('leaf', majority, len(y))
    f, t, _ = best_split(X, y)
    if f is None:
        return ('leaf', majority, len(y))
    mask = X[:, f] <= t
    left = build_tree(X[mask], y[mask], depth + 1, max_depth, min_samples)
    right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_samples)
    return ('node', f, t, left, right)

def predict_one(tree, x):
    while tree[0] == 'node':
        _, f, t, left, right = tree
        tree = left if x[f] <= t else right
    return tree[1]

def predict(tree, X):
    return np.array([predict_one(tree, x) for x in X])

def count_leaves(tree):
    return 1 if tree[0] == 'leaf' else count_leaves(tree[3]) + count_leaves(tree[4])

tree = build_tree(Xtr, ytr, max_depth=4, min_samples=5)
sk = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, criterion='gini',
                            random_state=0).fit(Xtr, ytr)
print('手写树叶子数:', count_leaves(tree))
print('根节点分裂: 特征', tree[1], '阈值', round(tree[2], 3))
print(f'手写 CART 训练/测试准确率: {accuracy_score(ytr, predict(tree, Xtr)):.4f} / '
      f'{accuracy_score(yte, predict(tree, Xte)):.4f}')
print(f'sklearn 训练/测试准确率: {accuracy_score(ytr, sk.predict(Xtr)):.4f} / '
      f'{accuracy_score(yte, sk.predict(Xte)):.4f}')
print(f'两模型测试集预测一致率: {np.mean(predict(tree, Xte) == sk.predict(Xte)):.4f}')
