# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 17 篇
《卷积神经网络：局部连接、权值共享与感受野》 — 6.5 结果可视化

原文：https://blog.csdn.net/2501_93881005/category_13211941.html
说明：代码从文章中逐字提取，每块自带 import 与数据，可独立运行。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import correlate2d
from sklearn.datasets import load_digits

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

BLUE, ORANGE, GREEN, RED = '#4C72B0', '#DD8452', '#55A868', '#C44E52'


def conv2d(X, K, stride=1, pad=0):
    if pad > 0:
        X = np.pad(X, pad, mode='constant')
    kh, kw = K.shape
    oh = (X.shape[0] - kh) // stride + 1
    ow = (X.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.sum(X[i * stride:i * stride + kh, j * stride:j * stride + kw] * K)
    return out


D = load_digits()
img = D.images[0]

kernels = {
    'Sobel-x\n(竖直边缘)': np.array([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]]),
    'Sobel-y\n(水平边缘)': np.array([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]]),
    '均值模糊': np.ones((3, 3)) / 9,
    '锐化': np.array([[0., -1., 0.], [-1., 5., -1.], [0., -1., 0.]]),
}

fig = plt.figure(figsize=(13, 10))

# (a) 一张图过四个核
ax_a = fig.add_subplot(2, 2, 1)
ax_a.axis('off')
ax_a.set_title('(a) 一张 8×8 图与四个卷积核的响应（末格为 ReLU 后）', fontsize=12, pad=10)
panels = [('原图', img, 'gray')]
for name, k in kernels.items():
    panels.append((name, conv2d(img, k, pad=1), 'magma'))
panels.append(('ReLU 后', np.maximum(conv2d(img, kernels['Sobel-x\n(竖直边缘)'], pad=1), 0), 'magma'))
for idx, (name, arr, cmap) in enumerate(panels):
    sub = ax_a.inset_axes([0.04 + (idx % 3) * 0.32, 0.52 - (idx // 3) * 0.48, 0.27, 0.40])
    sub.imshow(arr, cmap=cmap)
    sub.set_title(name, fontsize=8.5)
    sub.set_xticks([]); sub.set_yticks([])

# (b) 参数量对比（对数刻度）
ax_b = fig.add_subplot(2, 2, 2)
labels = ['全连接\n150528 → 1000', '卷积层\n3×3×3 → 64']
vals = [150529000, 1792]
bars = ax_b.barh(labels, vals, color=[RED, BLUE], height=0.45)
ax_b.set_xscale('log')
ax_b.set_xlim(1, 8e9)
ax_b.set_xlabel('参数量（对数刻度）', fontsize=11)
ax_b.set_title('(b) 同样接 1000 类输出：8.4 万倍差距', fontsize=12)
for b, v in zip(bars, vals):
    if v > 1e6:
        ax_b.text(v * 0.75, b.get_y() + b.get_height() / 2, f'{v:,}',
                  va='center', ha='right', fontsize=11, color='white')
    else:
        ax_b.text(v * 1.6, b.get_y() + b.get_height() / 2, f'{v:,}', va='center', fontsize=11)
ax_b.grid(axis='x', alpha=0.3)

# (c) 感受野与参数量
ax_c = fig.add_subplot(2, 2, 3)
depths = np.arange(1, 6)
rfs = [3, 5, 7, 9, 11]
p_same = [d * (9 * 64 * 64 + 64) for d in depths]
ax_c.bar(depths, rfs, color=GREEN, width=0.55, label='感受野')
for x, r in zip(depths, rfs):
    ax_c.text(x, r + 0.2, f'{r}', ha='center', fontsize=10, fontweight='bold')
ax_c.set_xlabel('3×3 卷积层数', fontsize=11)
ax_c.set_ylabel('感受野边长', fontsize=11)
ax_c.set_ylim(0, 13)
ax_c.set_xticks(depths)
ax_c2 = ax_c.twinx()
ax_c2.plot(depths, p_same, 'o-', color=ORANGE, lw=1.8, ms=6, label='参数量（C=64）')
ax_c2.set_ylabel('参数量', fontsize=11, color=ORANGE)
ax_c2.tick_params(axis='y', labelcolor=ORANGE)
ax_c2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda v, p: f'{v/1e4:.0f}万' if v > 0 else '0'))
ax_c.set_title('(c) 每加一层 3×3，感受野 +2；参数只线性增长', fontsize=12)

# (d) 小样本下的表现（数值来自 6.4 节实跑）
ax_d = fig.add_subplot(2, 2, 4)
per_class = [5, 10, 20, 134]
mlp = [0.7593, 0.8130, 0.9148, 0.9741]
cnn = [0.8259, 0.8870, 0.9463, 0.9833]
ax_d.plot(per_class, mlp, 'o-', color=RED, lw=2, ms=7, label='MLP 64-128-10（9610 参数）')
ax_d.plot(per_class, cnn, 's-', color=BLUE, lw=2, ms=7, label='卷积特征 + LR（1290 参数）')
for x, m, c in zip(per_class, mlp, cnn):
    ax_d.annotate(f'{m:.3f}', (x, m), textcoords='offset points', xytext=(0, -14),
                  ha='center', fontsize=8.5, color=RED)
    ax_d.annotate(f'{c:.3f}', (x, c), textcoords='offset points', xytext=(0, 8),
                  ha='center', fontsize=8.5, color=BLUE)
ax_d.set_xscale('log')
ax_d.set_xticks(per_class)
ax_d.set_xticklabels([f'{p}\n({p*10})' for p in per_class])
ax_d.set_xlabel('每类训练样本数（括号内为总数）', fontsize=11)
ax_d.set_ylabel('测试准确率', fontsize=11)
ax_d.set_ylim(0.72, 1.0)
ax_d.legend(fontsize=9, loc='lower right')
ax_d.grid(alpha=0.3)
ax_d.set_title('(d) 样本越少，参数少的结构越占优', fontsize=12)

fig.suptitle('卷积神经网络：局部连接、权值共享与感受野', fontsize=15, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig('17-卷积神经网络结果图.png', dpi=150)
print('图已保存')
