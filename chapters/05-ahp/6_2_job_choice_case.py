# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 05 篇
《层次分析法AHP：从决策困境到量化排序》 — 6.2 完整应用案例：应届生选工作

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np

class AHP:
    """层次分析法工具类"""
    def __init__(self, matrix):
        self.matrix = np.array(matrix, dtype=float)
        self.n = self.matrix.shape[0]
        self.weights = None
        self.CR = None
        self._check_reciprocal()
    
    def _check_reciprocal(self):
        """检查互反性：a_ij * a_ji 应近似为 1"""
        for i in range(self.n):
            for j in range(i+1, self.n):
                if abs(self.matrix[i, j] * self.matrix[j, i] - 1) > 0.01:
                    raise ValueError(f"判断矩阵不满足互反性：a[{i},{j}] * a[{j},{i}] != 1")
    
    def calc_weights(self):
        """用特征向量法计算权重"""
        eigenvalues, eigenvectors = np.linalg.eig(self.matrix)
        max_idx = np.argmax(eigenvalues.real)
        self.lambda_max = eigenvalues[max_idx].real
        w = eigenvectors[:, max_idx].real
        w = w * np.sign(w.sum())
        self.weights = w / w.sum()
        return self.weights
    
    def consistency_check(self):
        """一致性检验，返回 (CI, RI, CR)"""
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
        """层次总排序"""
        criteria_w = np.array(criteria_w)
        alternative_w = np.array(alternative_w)
        assert alternative_w.shape[1] == len(criteria_w), "方案权重矩阵列数应等于准则数"
        return alternative_w @ criteria_w
    
    def is_consistent(self):
        if self.CR is None:
            self.consistency_check()
        return self.CR < 0.1

# ===== 完整案例：应届生选工作 =====

# 准则层判断矩阵
criteria_matrix = [
    [1,   3,   5],
    [1/3, 1,   3],
    [1/5, 1/3, 1]
]
ahp = AHP(criteria_matrix)
ahp.calc_weights()

# 三个准则下的方案判断矩阵
salary_matrix = [
    [1,   3,   5],
    [1/3, 1,   2],
    [1/5, 1/2, 1]
]
growth_matrix = [
    [1,   3,   1/2],
    [1/3, 1,   1/5],
    [2,   5,   1]
]
balance_matrix = [
    [1,   1/3, 2],
    [3,   1,   5],
    [1/2, 1/5, 1]
]

# 计算每个准则下方案的权重
w_salary = AHP(salary_matrix).calc_weights()
w_growth = AHP(growth_matrix).calc_weights()
w_balance = AHP(balance_matrix).calc_weights()

print(f"薪资维度得分：{np.round(w_salary, 4)}")
print(f"发展空间得分：{np.round(w_growth, 4)}")
print(f"工作平衡得分：{np.round(w_balance, 4)}")

# 准则权重（从 ahp 对象取，避免硬编码）
w_criteria = ahp.weights

# 方案层权重矩阵：每行一个方案（A/B/C），每列一个准则（薪资/发展/平衡）
alt_matrix = np.array([w_salary, w_growth, w_balance]).T  # shape=(方案数3, 准则数3)

# 层次总排序（用 AHP 类的静态方法）
scores = AHP.total_weight(w_criteria, alt_matrix)
score_A, score_B, score_C = scores

print(f"\nA公司总分：{score_A:.4f}")
print(f"B公司总分：{score_B:.4f}")
print(f"C公司总分：{score_C:.4f}")

# 动态排序（不写死三元表达式）
order = sorted(["A", "B", "C"], key=lambda x: {"A": score_A, "B": score_B, "C": score_C}[x], reverse=True)
print(f"排序：{' > '.join(order)}")
print(f"最优方案：{order[0]}")
