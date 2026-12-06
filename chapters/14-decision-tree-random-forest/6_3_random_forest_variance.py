# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 14 篇
《决策树与随机森林：从单树到集成》 — 6.3 从单树到随机森林：把波动压平

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

print(f"{'模型':>12} | {'训练':>7} | {'测试':>7}")
for name, m in [('单棵决策树', DecisionTreeClassifier(random_state=0)),
                ('Bagging(100)', BaggingClassifier(
                    estimator=DecisionTreeClassifier(random_state=0),
                    n_estimators=100, random_state=0)),
                ('随机森林(100)', RandomForestClassifier(n_estimators=100, random_state=0)),
                ('随机森林(500)', RandomForestClassifier(n_estimators=500, random_state=0))]:
    m.fit(Xtr, ytr)
    print(f'{name:>12} | {accuracy_score(ytr, m.predict(Xtr)):>7.4f} | '
          f'{accuracy_score(yte, m.predict(Xte)):>7.4f}')

print(f"\n{'树数量':>5} | {'单树平均':>9} | {'随机森林':>9} | {'OOB':>7}")
for n in [1, 5, 10, 25, 50, 100, 200]:
    rf = RandomForestClassifier(n_estimators=n, oob_score=(n >= 25),
                                random_state=0, n_jobs=-1).fit(Xtr, ytr)
    oob = f'{rf.oob_score_:.4f}' if n >= 25 else '-'
    rng = np.random.default_rng(0)
    accs = []
    for _ in range(min(n, 50)):          # 同一组 bootstrap 样本上训练的单树
        idx = rng.integers(0, len(ytr), len(ytr))
        t = DecisionTreeClassifier(random_state=0).fit(Xtr[idx], ytr[idx])
        accs.append(accuracy_score(yte, t.predict(Xte)))
    print(f'{n:>5} | {np.mean(accs):>9.4f} | '
          f'{accuracy_score(yte, rf.predict(Xte)):>9.4f} | {oob:>7}')

rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1).fit(Xtr, ytr)
pairs = [np.mean(rf.estimators_[i].predict(Xte) != rf.estimators_[j].predict(Xte))
         for i in range(20) for j in range(i + 1, 20)]
print(f'\n100 棵树两两预测分歧率均值: {np.mean(pairs):.4f}')
