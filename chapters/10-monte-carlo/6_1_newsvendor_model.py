# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 10 篇
《蒙特卡洛方法：用随机抽样求解确定性问题》 — 6.1 报童模型：解析解 vs 蒙特卡洛

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(2026)   # 固定种子，保证结果可复现

# ---- 参数 ----
p, c, s = 12.0, 6.0, 2.0        # 售价、进价、残值
mu, sigma = 100.0, 20.0         # 需求均值、标准差

# ---- 1) 解析最优订货量 ----
cr = (p - c) / (p - s)          # 临界分位数
Q_star = mu + sigma * norm.ppf(cr)

# ---- 2) 解析期望利润 ----
def expected_profit(Q):
    z = (Q - mu) / sigma
    return (p - c) * Q - (p - s) * ((Q - mu) * norm.cdf(z) + sigma * norm.pdf(z))

# ---- 3) 蒙特卡洛：抽 10 万次需求 ----
n = 100_000
D = rng.normal(mu, sigma, n)
profit = p * np.minimum(Q_star, D) + s * np.maximum(Q_star - D, 0) - c * Q_star

est = profit.mean()
se = profit.std(ddof=1) / np.sqrt(n)

print(f"临界分位数 = {cr:.2f}")
print(f"最优订货量 Q* = {Q_star:.2f}")
print(f"解析期望利润 = {expected_profit(Q_star):.2f}")
print(f"MC 估计 = {est:.2f} ± {1.96 * se:.2f}（95% 置信区间）")

# ---- 4) 不同订货量的期望利润（解析）----
for Q in [90, 95, 100, 105, 110, 115, 120]:
    print(f"Q={Q:3d}  期望利润={expected_profit(Q):8.2f}")

# ---- 5) 公共随机数：四个订货量共用同一批需求样本 ----
for Q in [95, 100, 105, 110]:
    pr = p * np.minimum(Q, D) + s * np.maximum(Q - D, 0) - c * Q
    print(f"Q={Q:3d}  MC={pr.mean():8.3f} ± {1.96 * pr.std(ddof=1) / np.sqrt(n):.2f}")
