# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 11 篇
《元胞自动机：从森林火灾到交通流》 — 6.3 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ---- 数据（与 6.1/6.2 相同的种子重算，保证可复现）----
from scipy.ndimage import convolve
K4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])

def fire_run(n, rho, p_burn, seed):
    r = np.random.default_rng(seed)
    grid = (r.random((n, n)) < rho).astype(np.int8)
    c = n // 2
    grid[c, c] = 2
    n_tree = (grid == 1).sum()
    while (grid == 2).any():
        burning = (grid == 2)
        nb = convolve(burning.astype(int), K4, mode="constant", cval=0)
        ignite = (grid == 1) & (nb > 0) & (r.random((n, n)) < p_burn)
        grid = grid.copy()
        grid[burning] = 0
        grid[ignite] = 2
    remain = (grid == 1).sum()
    return (n_tree - remain) / n_tree if n_tree > 0 else 0.0, grid

rhos1 = [0.45, 0.50, 0.55, 0.58, 0.59, 0.60, 0.62, 0.65, 0.70, 0.80]
m1 = [np.mean([fire_run(100, r0, 1.0, 11000 + 13 * k)[0] for k in range(50)]) for r0 in rhos1]
rhos2 = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
m2 = [np.mean([fire_run(100, r0, 0.8, 17000 + 13 * k)[0] for k in range(30)]) for r0 in rhos2]

# 火灾快照
r = np.random.default_rng(42)
orig = (r.random((100, 100)) < 0.65)
frac, final = fire_run(100, 0.65, 1.0, 42)
disp = np.full((100, 100), 0)
disp[orig & (final == 1)] = 1   # 幸存
disp[orig & (final == 0)] = 2   # 烧毁

# NaSch 数据（用 6.2 的输出重算，或直接读入）
Ns = [30, 50, 70, 80, 90, 100, 110, 120, 130, 150, 200, 300, 400, 500, 600, 700, 800, 900]
rhos_n = np.array(Ns) / 1000

def nasch(L, N, vmax, p, T_warm, T_meas, seed=0):
    r = np.random.default_rng(seed)
    pos = np.sort(r.choice(L, N, replace=False))
    v = r.integers(0, vmax + 1, N)
    flow = 0.0
    for t in range(T_warm + T_meas):
        v = np.minimum(v + 1, vmax)
        gap = (np.roll(pos, -1) - pos - 1) % L
        v = np.minimum(v, gap)
        slow = r.random(N) < p
        v = np.where(slow, np.maximum(v - 1, 0), v)
        pos = (pos + v) % L
        if t >= T_warm:
            flow += v.sum() / L
    return flow / T_meas

Js = [nasch(1000, N, 5, 0.3, 2000, 2000, seed=17) for N in Ns]

# 时空图（与 6.2 相同的参数，重算一遍，保证本段可独立运行）
rng2 = np.random.default_rng(3)
L2, N2, vmax2, p2, T2 = 200, 50, 5, 0.3, 120
pos2 = np.sort(rng2.choice(L2, N2, replace=False))
v2 = np.zeros(N2, dtype=int)
img = np.zeros((T2, L2), dtype=np.int8)
for t in range(T2):
    img[t, pos2] = 1
    v2 = np.minimum(v2 + 1, vmax2)
    gap2 = (np.roll(pos2, -1) - pos2 - 1) % L2
    v2 = np.minimum(v2, gap2)
    slow2 = rng2.random(N2) < p2
    v2 = np.where(slow2, np.maximum(v2 - 1, 0), v2)
    pos2 = (pos2 + v2) % L2

# ---- 绘图 ----
fig, ax = plt.subplots(2, 2, figsize=(13, 10))

a = ax[0, 0]
a.plot(rhos1, m1, 'o-', color='#4C72B0', lw=2, ms=5, label='蔓延概率 p=1.0')
a.plot(rhos2, m2, 's-', color='#DD8452', lw=2, ms=5, label='蔓延概率 p=0.8')
a.axvline(0.5927, color='#C44E52', ls='--', lw=1.5, label=r'理论逾渗阈值 $\rho_c\approx0.593$')
a.set_xlabel(r'树木密度 $\rho$')
a.set_ylabel('烧毁比例')
a.set_title('(a) 森林火灾：密度超过阈值，火灾"突然"失控')
a.legend(fontsize=9)
a.grid(alpha=0.3)

b = ax[0, 1]
cmap = ListedColormap(['#F2F2F2', '#55A868', '#C44E52'])
b.imshow(disp, cmap=cmap, vmin=0, vmax=2, interpolation='nearest')
b.set_title(f'(b) 一次模拟的灾后图（$\\rho$=0.65，烧毁 {frac*100:.1f}%）')
b.set_xticks([]); b.set_yticks([])
b.legend(handles=[Patch(color='#F2F2F2', label='空地'), Patch(color='#55A868', label='幸存树木'),
                  Patch(color='#C44E52', label='烧毁区域')], fontsize=9, loc='upper right')

c = ax[1, 0]
c.plot(rhos_n, Js, 'o-', color='#4C72B0', lw=2, ms=5, label='NaSch 模拟（p=0.3）')
rr = np.linspace(0.005, 1, 200)
c.plot(rr, np.minimum(5 * rr, 1 - rr), '--', color='#DD8452', lw=1.5, label='无随机慢化 p=0（理论）')
c.axvline(0.11, color='#C44E52', ls=':', lw=1.5, label=r'临界密度 $\rho^*\approx0.11$')
c.set_xlabel(r'车辆密度 $\rho$（辆/格）')
c.set_ylabel('流量 J（辆/步）')
c.set_title('(c) 交通流基本图：密度不是越大越好')
c.legend(fontsize=9)
c.grid(alpha=0.3)
c.set_xlim(0, 0.95)

d = ax[1, 1]
d.imshow(img, cmap='Greys', aspect='auto', origin='upper', interpolation='nearest')
d.set_xlabel('位置（格）')
d.set_ylabel('时间（步）')
d.set_title(r'(d) 时空图（$\rho$=0.25）：幽灵堵车带向上游传播')

plt.tight_layout()
plt.savefig('11-元胞自动机结果图.png', dpi=150, bbox_inches='tight')
plt.show()
