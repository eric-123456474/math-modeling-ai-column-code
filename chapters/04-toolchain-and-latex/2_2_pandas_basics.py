# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 2.2 Pandas：数据处理的瑞士军刀

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import pandas as pd

# 1. 读入赛题数据（国赛数据常是 CSV/Excel）
df = pd.read_csv('data.csv', encoding='utf-8')

# 2. 快速查看数据
print(df.head())          # 前5行
print(df.describe())      # 统计描述
print(df.info())          # 列信息和缺失值

# 3. 缺失值处理
df = df.dropna()          # 删除含缺失值的行
df['列名'] = df['列名'].fillna(df['列名'].mean())  # 用均值填充

# 4. 分组聚合（RFM 分析、统计各地区数据）
grouped = df.groupby('地区')['销售额'].agg(['mean', 'sum', 'count'])

# 5. 条件筛选
high_sales = df[df['销售额'] > df['销售额'].median()]

# 6. 导出结果
df.to_csv('result.csv', index=False, encoding='utf-8-sig')
