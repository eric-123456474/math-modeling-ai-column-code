# -*- coding: utf-8 -*-
"""把专栏文章中的 Python 代码块同步到 chapters/，可选一键提交并推送。

用法：
    python tools/sync.py            # 只同步到本地
    python tools/sync.py --push     # 同步 + commit + push

约定：
    - 文章源目录默认为本仓库的上一级目录，可用 --source 指定；
    - 每篇文章的代码块按 CHAPTERS 中的文件名顺序对应，新增代码块会以 block_NN.py 落盘并给出提示；
    - 第 04 篇的工具链片段带有手工补充的前置数据，见 PREAMBLES。
"""
import argparse
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUMN = "https://blog.csdn.net/2501_93881005/category_13211941.html"

HEADER = '''# -*- coding: utf-8 -*-
"""
数学建模 × AI 专栏 · 第 {num} 篇
《{title}》 — {section}

原文：{column}
说明：{note}
"""
'''

NOTE_VERBATIM = "代码从文章中逐字提取，每块自带 import 与数据，可独立运行。"
NOTE_PATCHED = "原文为 API 速查片段，文件内已补最小可运行数据（见下方注释），正文代码未改动。"

# 篇号, 目录名, 文章文件名, 各代码块对应的文件名
CHAPTERS = [
    ("04", "toolchain-and-latex", "04-数模工具链与LaTeX排版：配齐你的兵器库.md",
     ["2_1_numpy_basics.py", "2_2_pandas_basics.py", "2_3_scipy_basics.py",
      "2_4_matplotlib_basics.py", "2_5_sklearn_basics.py", "2_6_pytorch_tensors.py",
      "2_6_pytorch_mlp.py", "6_model_solving_queue.py"]),
    ("05", "ahp", "05-层次分析法AHP：从决策困境到量化排序.md",
     ["5_4_weight_computation.py", "6_1_ahp_implementation.py", "6_2_job_choice_case.py",
      "6_2_job_choice_plot.py", "6_3_ahp_vs_shap.py"]),
    ("06", "entropy-topsis", "06-熵权法与TOPSIS：数据驱动的客观评价.md",
     ["7_2_full_pipeline.py", "7_3_visualization.py", "7_4_result_interpretation.py"]),
    ("07", "linear-regression", "07-线性回归与正则化：从最小二乘到岭回归、LASSO.md",
     ["6_2_normal_equation.py", "6_3_overfitting_experiment.py",
      "6_4_scaling_and_regularization.py", "6_5_visualization.py"]),
    ("08", "linear-programming", "08-线性规划与单纯形法：生产调度的最优解.md",
     ["6_2_linprog_and_vertex_enumeration.py", "6_3_shadow_price_sensitivity.py",
      "6_4_graphical_method.py"]),
    ("09", "logistic-regression", "09-逻辑回归与信用违约预测：从S曲线到分类器.md",
     ["6_1_data_generation.py", "6_2_gradient_descent_from_scratch.py",
      "6_3_sklearn_comparison.py", "6_4_threshold_sensitivity.py", "6_5_visualization.py"]),
    ("10", "monte-carlo", "10-蒙特卡洛方法：用随机抽样求解确定性问题.md",
     ["6_1_newsvendor_model.py", "6_2_var_cvar_portfolio.py",
      "6_3_variance_reduction.py", "6_4_visualization.py"]),
    ("11", "cellular-automata", "11-元胞自动机：从森林火灾到交通流.md",
     ["6_1_forest_fire_percolation.py", "6_2_nasch_traffic_flow.py", "6_3_visualization.py"]),
    ("12", "kmeans-gmm", "12-KMeans与GMM：从硬划分到软划分.md",
     ["6_1_kmeans_from_scratch.py", "6_2_initialization_sensitivity.py",
      "6_3_gmm_em.py", "6_4_choosing_k.py", "6_5_visualization.py"]),
    ("13", "pca", "13-PCA主成分分析：从特征值分解到自编码器.md",
     ["6_1_pca_eig_svd.py", "6_2_digits_variance_ratio.py", "6_3_pca_denoising.py",
      "6_4_linear_autoencoder.py", "6_5_visualization.py"]),
    ("14", "decision-tree-random-forest", "14-决策树与随机森林：从单树到集成.md",
     ["6_1_cart_from_scratch.py", "6_2_depth_and_overfitting.py",
      "6_3_random_forest_variance.py", "6_4_feature_importance.py", "6_5_visualization.py"]),
    ("15", "svm", "15-支持向量机：最大间隔、对偶与核技巧.md",
     ["6_1_dual_qp_svm.py", "6_2_soft_margin.py", "6_3_kernel_trick.py",
      "6_4_rbf_svm_from_scratch.py", "6_5_visualization.py"]),
    ("16", "neural-network-backprop", "16-神经网络与反向传播：从感知机到多层网络.md",
     ["6_1_perceptron_vs_mlp.py", "6_2_backprop_from_scratch.py",
      "6_3_vanishing_gradient.py", "6_4_width_and_activation.py", "6_5_visualization.py"]),
    ("17", "cnn", "17-卷积神经网络：局部连接、权值共享与感受野.md",
     ["6_1_conv2d_and_params.py", "6_2_edges_and_equivariance.py",
      "6_3_receptive_field.py", "6_4_cnn_vs_mlp.py", "6_5_visualization.py"]),
]

# 第 04 篇速查片段的运行前置数据（原文未包含，仅为可执行）
PATCH_BANNER = """# ---------------------------------------------------------------
# 仓库补充：以下 {n} 行为运行本片段所需的前置数据
# ---------------------------------------------------------------
{code}

# ---------------------------------------------------------------
# 以下为文章原文代码
# ---------------------------------------------------------------
"""

PREAMBLES = {
    "2_3_scipy_basics.py": PATCH_BANNER.format(n=4, code="import numpy as np\n"
        "rng = np.random.default_rng(0)\n"
        "t_data = np.linspace(0, 60, 25)\n"
        "y_data = 400 / (1 + 99 * np.exp(-0.03 * t_data)) + rng.normal(0, 7, t_data.size)"),
    "2_4_matplotlib_basics.py": PATCH_BANNER.format(n=7, code="import numpy as np\n"
        "t = np.linspace(0, 60, 13)\n"
        "true_data = 400 / (1 + 99 * np.exp(-0.03 * t))\n"
        "pred_data = true_data * 1.02\n"
        "x, y1 = np.arange(5), np.array([3, 5, 4, 7, 6])\n"
        "categories, values = ['A', 'B', 'C', 'D'], [12, 9, 15, 7]\n"
        "X, Y = np.meshgrid(np.linspace(-3, 3, 40), np.linspace(-3, 3, 40))\n"
        "Z = np.sin(np.hypot(X, Y))"),
    "2_5_sklearn_basics.py": PATCH_BANNER.format(n=4, code="import numpy as np\n"
        "rng = np.random.default_rng(0)\n"
        "X = rng.normal(size=(120, 4))\n"
        "y = (X[:, 0] * 1.5 - X[:, 1] * 0.8 + rng.normal(0, 0.3, 120) > 0).astype(int)"),
}


def write_if_changed(path, text):
    old = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = f.read()
    if old != text:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return True
    return False


def sync(source):
    changed = 0
    for num, slug, article, names in CHAPTERS:
        path = os.path.join(source, article)
        if not os.path.exists(path):
            print(f"[跳过] 找不到文章：{article}")
            continue
        with open(path, encoding="utf-8") as f:
            md = f.read()
        blocks = re.findall(r"```python\n(.*?)```", md, re.S)
        headings = [(m.start(), m.group(1).strip()) for m in re.finditer(r"^### (.+)$", md, re.M)]
        title = re.sub(r"^\d+-", "", article)[:-3]
        out = os.path.join(REPO, "chapters", f"{num}-{slug}")
        os.makedirs(out, exist_ok=True)
        if len(blocks) != len(names):
            print(f"[提示] {num} 篇代码块数 {len(blocks)} 与映射 {len(names)} 不一致，"
                  f"多出的块将以 block_NN.py 命名，请补充到 CHAPTERS")
        for i, blk in enumerate(blocks, 1):
            name = names[i - 1] if i <= len(names) else f"block_{i:02d}.py"
            pos = md.index("```python\n" + blk)
            prev = [h for p, h in headings if p < pos]
            section = prev[-1] if prev else "-"
            note = NOTE_PATCHED if name in PREAMBLES else NOTE_VERBATIM
            text = HEADER.format(num=num, title=title, section=section,
                                 column=COLUMN, note=note)
            if name in PREAMBLES:
                text += "\n" + PREAMBLES[name] + "\n"
            text += blk.rstrip() + "\n"
            if write_if_changed(os.path.join(out, name), text):
                changed += 1
                print(f"[更新] chapters/{num}-{slug}/{name}")
        print(f"[完成] {num}-{slug}：{len(blocks)} 个代码块")
    print(f"\n共更新 {changed} 个文件")
    return changed


def run(cmd):
    print("+ " + " ".join(cmd))
    return subprocess.call(cmd, cwd=REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.dirname(REPO),
                    help="专栏文章所在目录（默认本仓库上一级）")
    ap.add_argument("--push", action="store_true", help="同步后提交并推送")
    args = ap.parse_args()

    sync(args.source)
    if not args.push:
        return
    run(["git", "add", "-A"])
    if subprocess.call(["git", "diff", "--cached", "--quiet"], cwd=REPO) == 0:
        print("没有需要提交的改动")
        return
    run(["git", "commit", "-m", "docs: sync code snippets from column articles"])
    run(["git", "push", "origin", "HEAD"])
    sys.exit(0)


if __name__ == "__main__":
    main()
