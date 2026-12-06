# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 10 篇
《蒙特卡洛方法：用随机抽样求解确定性问题》 — 6.3 方差缩减与收敛速度

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.stats import norm

# ---- 对偶变量法（报童模型）----
rng = np.random.default_rng(7)
p, c, s, mu, sigma = 12.0, 6.0, 2.0, 100.0, 20.0
Q = 105.07
m = 50_000

u = rng.random(m)
D1 = mu + sigma * norm.ppf(u)          # 一个偏小
D2 = mu + sigma * norm.ppf(1 - u)      # 一个偏大，误差反向
g1 = p * np.minimum(Q, D1) + s * np.maximum(Q - D1, 0) - c * Q
g2 = p * np.minimum(Q, D2) + s * np.maximum(Q - D2, 0) - c * Q
g = (g1 + g2) / 2

se_anti = g.std(ddof=1) / np.sqrt(m)
se_ind = np.concatenate([g1, g2]).std(ddof=1) / np.sqrt(2 * m)

print(f"对偶估计 = {g.mean():.3f}，标准误 = {se_anti:.3f}")
print(f"独立 10 万样本标准误 = {se_ind:.3f}")
print(f"两半相关系数 = {np.corrcoef(g1, g2)[0, 1]:.3f}")
print(f"方差缩减倍数 = {(se_ind / se_anti) ** 2:.2f}")

# ---- 收敛速度：1/sqrt(n) ----
rng2 = np.random.default_rng(2026)
D = rng2.normal(mu, sigma, 1_000_000)
pr = p * np.minimum(Q, D) + s * np.maximum(Q - D, 0) - c * Q
for n in [100, 1000, 10000, 100000, 1000000]:
    sub = pr[:n]
    print(f"n={n:>7}: 估计 {sub.mean():8.3f}，标准误 {sub.std(ddof=1) / np.sqrt(n):.3f}")
