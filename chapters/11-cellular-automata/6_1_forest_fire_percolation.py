# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 11 篇
《元胞自动机：从森林火灾到交通流》 — 6.1 森林火灾：逾渗曲线

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
from scipy.ndimage import convolve

# von Neumann 4-邻域卷积核（上下左右）
K4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])

def fire_run(n, rho, p_burn, seed):
    """跑一次森林火灾，返回烧毁比例"""
    r = np.random.default_rng(seed)
    grid = (r.random((n, n)) < rho).astype(np.int8)   # 1=树
    c = n // 2
    grid[c, c] = 2                                    # 中心点火
    n_tree = (grid == 1).sum()
    while (grid == 2).any():
        burning = (grid == 2)
        nb = convolve(burning.astype(int), K4, mode="constant", cval=0)
        ignite = (grid == 1) & (nb > 0) & (r.random((n, n)) < p_burn)
        grid = grid.copy()
        grid[burning] = 0        # 火烧完变空地
        grid[ignite] = 2         # 树被引燃
    remain = (grid == 1).sum()
    return (n_tree - remain) / n_tree if n_tree > 0 else 0.0

# 每个密度独立重复 50 次取平均
print("密度 | p=1.0 烧毁比例（50次均值±标准差）")
for rho in [0.45, 0.50, 0.55, 0.58, 0.59, 0.60, 0.62, 0.65, 0.70, 0.80]:
    fs = [fire_run(100, rho, 1.0, 11000 + 13 * k) for k in range(50)]
    print(f"{rho:.2f}  {np.mean(fs):.3f} ± {np.std(fs):.3f}")

print("\np=0.8 对照（30次均值）")
for rho in [0.60, 0.65, 0.70, 0.75, 0.80, 0.90]:
    fs = [fire_run(100, rho, 0.8, 17000 + 13 * k) for k in range(30)]
    print(f"{rho:.2f}  {np.mean(fs):.3f}")
