# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 05 篇
《层次分析法AHP：从决策困境到量化排序》 — 6.2 完整应用案例：应届生选工作

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
# 需先运行上面步骤 3 的代码，score_A/score_B/score_C 已在内存中
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

companies = ['A公司', 'B公司', 'C公司']
scores = [0.5168, 0.2425, 0.2407]  # 即 score_A, score_B, score_C

plt.figure(figsize=(8, 5))
bars = plt.bar(companies, scores, color=['#4C72B0', '#55A868', '#C44E52'])
plt.ylabel('综合得分')
plt.title('三家公司综合得分对比（AHP）')
for bar, score in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{score:.3f}', ha='center', va='bottom')
plt.ylim(0, max(scores) * 1.15)
plt.tight_layout()
plt.savefig('ahp_result.png', dpi=150)
plt.show()
