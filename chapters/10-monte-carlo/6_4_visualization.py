# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 10 篇
《蒙特卡洛方法：用随机抽样求解确定性问题》 — 6.4 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# ================= 左图：组合损益分布 =================
rng = np.random.default_rng(2026)
w = np.array([0.6, 0.4])
mu2 = np.array([0.08, 0.12])
sig2 = np.array([0.15, 0.25])
rho, df, N = 0.3, 5, 500_000

R = np.array([[1.0, rho], [rho, 1.0]])
L = np.linalg.cholesky(R)
z = rng.standard_normal((N, 2)) @ L.T
chi = rng.chisquare(df, N)
t = z / np.sqrt(chi / df)[:, None]
r = mu2 + sig2 * t / np.sqrt(df / (df - 2))
rp = np.maximum(r @ w, -1.0)
cap = 1000.0
pnl = cap * rp

mup = w @ mu2
sigp = np.sqrt(w @ np.diag(sig2**2) @ w + 2 * w[0] * w[1] * rho * sig2[0] * sig2[1])

# ================= 右图：收敛过程 =================
rng2 = np.random.default_rng(2026)
p, c, s, Mu, Sig = 12.0, 6.0, 2.0, 100.0, 20.0
Q = 105.07
D = rng2.normal(Mu, Sig, 200_000)
g = p * np.minimum(Q, D) + s * np.maximum(Q - D, 0) - c * Q
k = np.arange(1, len(g) + 1)
run = np.cumsum(g) / k
se = g.std(ddof=1) / np.sqrt(k)
start = 20

fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# ---- 左：损益直方图（对数纵轴看清尾部）----
ax[0].hist(pnl, bins=200, range=(-1000, 900), density=True,
           color='#4C72B0', alpha=0.75, label='蒙特卡洛模拟')
xs = np.linspace(-1000, 900, 800)
ax[0].plot(xs, norm.pdf(xs, mup * cap, sigp * cap),
           color='#DD8452', lw=2, ls='--', label='正态假设')
var95 = -np.percentile(rp, 5) * cap
cvar95 = -rp[rp <= np.percentile(rp, 5)].mean() * cap
ax[0].axvline(-var95, color='#C44E52', lw=2, label=f'VaR 95% = {var95:.0f} 万')
ax[0].axvline(-cvar95, color='#55A868', lw=2, ls=':', label=f'CVaR 95% = {cvar95:.0f} 万')
ax[0].set_yscale('log')
ax[0].set_ylim(1e-5, 6e-3)
ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'1e{int(round(np.log10(v)))}'))
ax[0].set_xlabel('年度损益（万元）')
ax[0].set_ylabel('概率密度（对数）')
ax[0].set_title('投资组合损益分布：肥尾与 VaR / CVaR')
ax[0].legend(fontsize=9, loc='upper right')
ax[0].grid(alpha=0.3, which='both')

# ---- 右：样本均值的收敛过程 ----
ax[1].fill_between(k[start:], (run - 1.96 * se)[start:], (run + 1.96 * se)[start:],
                   color='#4C72B0', alpha=0.25, label='95% 置信带')
ax[1].plot(k[start:], run[start:], color='#4C72B0', lw=1.3, label='累计均值')
ax[1].axhline(522.73, color='#C44E52', lw=1.5, ls='--', label='解析解 522.73')
ax[1].set_xscale('log')
ax[1].set_xlim(start, 2e5)
ax[1].set_xlabel('样本数 n（对数轴）')
ax[1].set_ylabel('期望利润估计')
ax[1].set_title('大数定律：样本越多，估计越稳（误差 ∝ 1/√n）')
ax[1].legend(fontsize=9, loc='upper right')
ax[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('10-蒙特卡洛结果图.png', dpi=150, bbox_inches='tight')
plt.show()
