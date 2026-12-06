# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 05 篇
《层次分析法AHP：从决策困境到量化排序》 — 6.1 AHP 的 Python 实现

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
        # Perron-Frobenius定理保证正互反矩阵的最大特征值对应正特征向量，
        # 但数值计算可能返回负号特征向量，整体翻转保证分量全正
        w = eigenvectors[:, max_idx].real
        w = w * np.sign(w.sum())
        self.weights = w / w.sum()  # 归一化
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
        """层次总排序：准则权重 × 方案权重矩阵
        criteria_w: 准则层权重 (m,)
        alternative_w: 方案层权重矩阵 (方案数, m)
        return: 各方案对总目标的综合权重 (方案数,)
        """
        criteria_w = np.array(criteria_w)
        alternative_w = np.array(alternative_w)
        assert alternative_w.shape[1] == len(criteria_w), \
            "方案权重矩阵列数应等于准则数"
        return alternative_w @ criteria_w
    
    @staticmethod
    def total_consistency_check(criteria_w, CIs, RIs):
        """层次总排序一致性检验
        criteria_w: 准则层权重 (m,)
        CIs: 各准则下方案层判断矩阵的 CI 列表 (m,)
        RIs: 各准则下方案层判断矩阵的 RI 列表 (m,)
        return: (CI_total, RI_total, CR_total, is_pass)
        """
        criteria_w = np.array(criteria_w)
        CIs = np.array(CIs)
        RIs = np.array(RIs)
        CI_total = np.sum(criteria_w * CIs)
        RI_total = np.sum(criteria_w * RIs)
        CR_total = CI_total / RI_total if RI_total != 0 else 0.0
        return CI_total, RI_total, CR_total, CR_total < 0.1
    
    def is_consistent(self):
        if self.CR is None:
            self.consistency_check()
        return self.CR < 0.1

# 测试：准则层判断矩阵
criteria_matrix = [
    [1,   3,   5],
    [1/3, 1,   3],
    [1/5, 1/3, 1]
]
ahp = AHP(criteria_matrix)
weights = ahp.calc_weights()
CI, RI, CR = ahp.consistency_check()
print(f"权重：{weights}")
print(f"λ_max = {ahp.lambda_max:.4f}")
print(f"CI = {CI:.4f}, RI = {RI:.4f}, CR = {CR:.4f}")
print(f"一致性：{'通过' if ahp.is_consistent() else '不通过'}")
