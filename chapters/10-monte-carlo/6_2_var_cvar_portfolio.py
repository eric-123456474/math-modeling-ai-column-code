# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 10 篇
《蒙特卡洛方法：用随机抽样求解确定性问题》 — 6.2 投资组合风险：厚尾分布下的 VaR 与 CVaR

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(2026)

# ---- 参数 ----
w = np.array([0.6, 0.4])            # 权重
mu = np.array([0.08, 0.12])         # 年化收益均值
sig = np.array([0.15, 0.25])        # 年化波动率
rho, df = 0.3, 5                    # 相关系数、t 分布自由度
N = 500_000
capital = 1000.0                    # 本金 1000 万

# ---- 1) 造相关的厚尾收益 ----
R = np.array([[1.0, rho], [rho, 1.0]])
L = np.linalg.cholesky(R)
z = rng.standard_normal((N, 2)) @ L.T        # 相关正态
chi = rng.chisquare(df, N)                   # 共同卡方因子（恐慌因子）
t = z / np.sqrt(chi / df)[:, None]           # 多元 t
r = mu + sig * t / np.sqrt(df / (df - 2))    # 标准化到目标波动率

# ---- 2) 组合收益，亏损下限 -100%（最多亏光本金）----
rp = np.maximum(r @ w, -1.0)
pnl = capital * rp

# ---- 3) VaR 与 CVaR ----
for a in [0.05, 0.01]:
    q = np.percentile(rp, a * 100)
    var = -q * capital
    cvar = -rp[rp <= q].mean() * capital
    print(f"{1 - a:.0%} 置信：VaR = {var:.2f} 万，CVaR = {cvar:.2f} 万")

print(f"亏损概率 = {np.mean(rp <= 0):.4f}")
print(f"亏损超 50% 的概率 = {np.mean(rp <= -0.5):.4f}")

# ---- 4) 正态假设下的 VaR（用于对比）----
mup = w @ mu
sigp = np.sqrt(w @ np.diag(sig**2) @ w + 2 * w[0] * w[1] * rho * sig[0] * sig[1])
for a in [0.05, 0.01]:
    print(f"{1 - a:.0%} 正态假设 VaR = {-(mup + norm.ppf(a) * sigp) * capital:.2f} 万")
