# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 04 篇
《数模工具链与LaTeX排版：配齐你的兵器库》 — 第六步：模型求解（Python 代码）

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def simulate_queue(lam, mu, c, sim_time=120, n_runs=100):
    """仿真 c 个窗口的排队系统，返回平均排队时间"""
    wait_times = []
    for _ in range(n_runs):
        # 生成到达事件（泊松过程）
        arrival_times = []
        t = 0
        while t < sim_time:
            t += np.random.exponential(1 / lam)
            if t < sim_time:
                arrival_times.append(t)
        
        # 每个窗口的下一个空闲时间
        window_free = np.zeros(c)
        waits = []
        
        for arr in arrival_times:
            # 选最早空闲的窗口
            earliest = np.argmin(window_free)
            service_start = max(arr, window_free[earliest])
            service_time = np.random.exponential(1 / mu)
            window_free[earliest] = service_start + service_time
            waits.append(service_start - arr)
        
        wait_times.append(np.mean(waits) if waits else 0)
    
    return np.mean(wait_times)

# 参数设定
lam = 5   # 每分钟来5个学生
mu = 2    # 每个窗口每分钟服务2个学生

# 对不同窗口数仿真
c_list = range(1, 11)
avg_waits = [simulate_queue(lam, mu, c) for c in c_list]

# 画图
plt.figure(figsize=(8, 5))
plt.plot(c_list, avg_waits, 'bo-')
plt.axhline(y=5, color='r', linestyle='--', label='5分钟阈值')
plt.xlabel('窗口数量'); plt.ylabel('平均排队时间（分钟）')
plt.title('食堂排队时间 vs 窗口数量')
plt.legend(); plt.grid(alpha=0.3)
plt.savefig('canteen_queue.png', dpi=150)
plt.show()

# 找满足排队时间<=5分钟的最小窗口数
optimal_c = min(c for c, w in zip(c_list, avg_waits) if w <= 5)
print(f'最优窗口数：{optimal_c}')
