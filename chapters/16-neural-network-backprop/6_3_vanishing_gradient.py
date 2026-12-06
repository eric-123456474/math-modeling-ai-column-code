# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 16 篇
《神经网络与反向传播：从感知机到多层网络》 — 6.3 梯度消失：10 层网络里，底层的梯度去哪了

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np

def layer_grad_norms(name, depth=10, width=64, seed=1):
    """构建 depth 层宽 width 的网络，返回各层回传梯度的范数（第 1 层最靠近输入）"""
    r = np.random.default_rng(seed)
    scale = np.sqrt(2 / width) if name == 'relu' else np.sqrt(1 / width)
    Ws = [r.normal(0, scale, (width, width)) for _ in range(depth)]
    a = r.normal(0, 1, (width, 1))
    acts = [a]
    for W in Ws:
        z = W @ a
        a = {'sigmoid': lambda t: 1 / (1 + np.exp(-t)),
             'tanh': np.tanh,
             'relu': lambda t: np.maximum(t, 0)}[name](z)
        acts.append(a)
    delta = np.ones_like(acts[-1])       # 假设损失对最后一层输出的梯度为全 1
    norms = []
    for l in range(depth - 1, -1, -1):
        if name == 'sigmoid':
            d = delta * acts[l + 1] * (1 - acts[l + 1])
        elif name == 'tanh':
            d = delta * (1 - acts[l + 1] ** 2)
        else:
            d = delta * (acts[l + 1] > 0)
        norms.append(np.linalg.norm(d))
        delta = Ws[l].T @ d
    return norms[::-1]

print('10 层、每层 64 个单元，各层回传梯度的范数：')
for name in ['sigmoid', 'tanh', 'relu']:
    ns = layer_grad_norms(name)
    print(f'{name:>8}: 第1层={ns[0]:.3e}, 第5层={ns[4]:.3e}, 第10层={ns[9]:.3e}, '
          f'第1层/第10层={ns[0] / ns[9]:.3e}')
