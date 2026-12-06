# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 11 篇
《元胞自动机：从森林火灾到交通流》 — 6.2 NaSch 交通流：基本图与时空图

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np

def nasch(L, N, vmax, p, T_warm, T_meas, seed=0):
    """NaSch 模型：环形公路，返回平均流量"""
    r = np.random.default_rng(seed)
    pos = np.sort(r.choice(L, N, replace=False))   # N 辆车随机放置
    v = r.integers(0, vmax + 1, N)
    flow = 0.0
    for t in range(T_warm + T_meas):
        v = np.minimum(v + 1, vmax)                          # 1.加速
        gap = (np.roll(pos, -1) - pos - 1) % L               # 与前车空格数
        v = np.minimum(v, gap)                               # 2.减速
        slow = r.random(N) < p
        v = np.where(slow, np.maximum(v - 1, 0), v)          # 3.随机慢化
        pos = (pos + v) % L                                  # 4.移动
        if t >= T_warm:
            flow += v.sum() / L
    return flow / T_meas

# 基本图：流量随密度变化
print("密度rho | 流量J")
for N in [30, 50, 70, 80, 90, 100, 110, 120, 130, 150,
          200, 300, 400, 500, 600, 700, 800, 900]:
    J = nasch(1000, N, 5, 0.3, 2000, 2000, seed=17)
    print(f"{N/1000:.2f}  {J:.4f}")

# 时空图数据
rng = np.random.default_rng(3)
L, N, vmax, p, T = 200, 50, 5, 0.3, 120
pos = np.sort(rng.choice(L, N, replace=False))
v = np.zeros(N, dtype=int)
img = np.zeros((T, L), dtype=np.int8)
for t in range(T):
    img[t, pos] = 1
    v = np.minimum(v + 1, vmax)
    gap = (np.roll(pos, -1) - pos - 1) % L
    v = np.minimum(v, gap)
    slow = rng.random(N) < p
    v = np.where(slow, np.maximum(v - 1, 0), v)
    pos = (pos + v) % L
print(f"\n时空图占用率={img.mean():.3f}（理论 {N/L}）")
