# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 05 篇
《层次分析法AHP：从决策困境到量化排序》 — AHP 权重 ↔ SHAP 值

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np

class AHP:
    def __init__(self, matrix):
        self.matrix = np.array(matrix, dtype=float)
        self.n = self.matrix.shape[0]
        self.weights = None
        self.CR = None
        self._check_reciprocal()

    def _check_reciprocal(self):
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if abs(self.matrix[i, j] * self.matrix[j, i] - 1) > 0.01:
                    raise ValueError(f"判断矩阵不满足互反性：a[{i},{j}] * a[{j},{i}] != 1")

    def calc_weights(self):
        eigenvalues, eigenvectors = np.linalg.eig(self.matrix)
        max_idx = np.argmax(eigenvalues.real)
        self.lambda_max = eigenvalues[max_idx].real
        w = eigenvectors[:, max_idx].real
        w = w * np.sign(w.sum())
        self.weights = w / w.sum()
        return self.weights

    def consistency_check(self):
        if self.weights is None:
            self.calc_weights()
        if self.n < 2:
            self.CI = self.RI = self.CR = 0.0
            return self.CI, self.RI, self.CR
        CI = (self.lambda_max - self.n) / (self.n - 1)
        RI_table = [0, 0, 0.52, 0.89, 1.12, 1.26, 1.36, 1.41, 1.46, 1.49, 1.52, 1.54, 1.56, 1.58, 1.59]
        RI = RI_table[self.n - 1] if self.n <= 15 else 1.59
        self.CR = CI / RI if RI != 0 else 0
        self.CI = CI
        self.RI = RI
        return self.CI, self.RI, self.CR

    @staticmethod
    def total_weight(criteria_w, alternative_w):
        criteria_w = np.array(criteria_w)
        alternative_w = np.array(alternative_w)
        assert alternative_w.shape[1] == len(criteria_w), "方案权重矩阵列数应等于准则数"
        return alternative_w @ criteria_w

    def is_consistent(self):
        if self.CR is None:
            self.consistency_check()
        return self.CR < 0.1


# ========== 案例：应届生选工作 ==========
# 准则层
criteria_matrix = [[1, 3, 5], [1/3, 1, 3], [1/5, 1/3, 1]]
ahp = AHP(criteria_matrix)
ahp.calc_weights()
CI, RI, CR = ahp.consistency_check()
print(f"准则层权重: {np.round(ahp.weights, 4)}")
print(f"λ_max={ahp.lambda_max:.4f}, CI={CI:.4f}, CR={CR:.4f}, 一致性: {'通过' if ahp.is_consistent() else '不通过'}")

# 方案层
salary_matrix = [[1, 3, 5], [1/3, 1, 2], [1/5, 1/2, 1]]
growth_matrix = [[1, 3, 1/2], [1/3, 1, 1/5], [2, 5, 1]]
balance_matrix = [[1, 1/3, 2], [3, 1, 5], [1/2, 1/5, 1]]

w_salary = AHP(salary_matrix).calc_weights()
w_growth = AHP(growth_matrix).calc_weights()
w_balance = AHP(balance_matrix).calc_weights()

print(f"\n薪资维度: {np.round(w_salary, 4)}")
print(f"发展空间: {np.round(w_growth, 4)}")
print(f"工作平衡: {np.round(w_balance, 4)}")

# 总排序
alt_matrix = np.array([w_salary, w_growth, w_balance]).T
scores = AHP.total_weight(ahp.weights, alt_matrix)
names = ["A公司", "B公司", "C公司"]
order = sorted(zip(names, scores), key=lambda x: x[1], reverse=True)
print(f"\n总排序:")
for name, score in order:
    print(f"  {name}: {score:.4f}")
print(f"最优方案: {order[0][0]}")
