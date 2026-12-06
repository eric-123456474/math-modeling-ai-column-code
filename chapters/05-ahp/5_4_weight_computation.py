# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 05 篇
《层次分析法AHP：从决策困境到量化排序》 — 5.4 第四步：计算权重

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np

def ahp_eigen(matrix):
    """方法一：特征向量法（推荐）"""
    A = np.array(matrix, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(A)
    max_idx = np.argmax(eigenvalues.real)
    w = eigenvectors[:, max_idx].real
    # 整体翻转符号，保证分量全正（比逐元素 np.abs 更严谨，保留相对符号关系）
    w = w * np.sign(w.sum())
    return w / w.sum()

def ahp_root(matrix):
    """方法二：几何平均法（根法）"""
    A = np.array(matrix, dtype=float)
    # 用对数形式避免大矩阵连乘溢出
    row_geo = np.exp(np.log(A).mean(axis=1))
    return row_geo / row_geo.sum()

def ahp_sum(matrix):
    """方法三：算术平均法（和法）"""
    A = np.array(matrix, dtype=float)
    A_norm = A / A.sum(axis=0)   # 每列归一化
    w = A_norm.mean(axis=1)       # 按行求平均（数学上已自动归一化）
    return w / w.sum()            # 再除一次消除浮点误差

def compare_methods(matrix):
    """三种方法对比"""
    return {
        "特征向量法": ahp_eigen(matrix),
        "根法":       ahp_root(matrix),
        "和法":       ahp_sum(matrix),
    }

# 测试：准则层判断矩阵
A = [
    [1,   3,   5],
    [1/3, 1,   3],
    [1/5, 1/3, 1]
]

results = compare_methods(A)
for name, w in results.items():
    print(f"{name}: {np.round(w, 4)}")
