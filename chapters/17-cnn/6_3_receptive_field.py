# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 17 篇
《卷积神经网络：局部连接、权值共享与感受野》 — 6.3 感受野：小核堆叠为什么够用

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np


def receptive(layers):
    """layers: [(k, stride), ...]，返回逐层感受野"""
    r, s = 1, 1
    out = []
    for k, st in layers:
        r = r + (k - 1) * s
        s = s * st
        out.append(r)
    return out


for depth in [1, 2, 3, 4, 5]:
    print(f'{depth} 层 3x3: 感受野 {receptive([(3, 1)] * depth)}')

# 感受野同为 7 的两种搭法，通道数固定为 64
p_stack = 3 * (9 * 64 * 64 + 64)
p_single = 49 * 64 * 64 + 64
print(f'\n同通道数 C=64、感受野同为 7 的两种搭法：')
print(f'  3 层 3x3 堆叠: {p_stack:,}')
print(f'  单层 7x7:      {p_single:,}')
print(f'  比值: {p_stack / p_single:.2f}，且堆叠版多出两次非线性')
