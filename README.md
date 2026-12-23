# Mathematical Modeling × AI: From Classic Models to Intelligent Methods

> Code companion to the CSDN column **数学建模 × AI：从经典模型到智能方法**
>
> *17 articles · 65 runnable Python snippets · every number in the articles is reproduced by the code in this repository*

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Articles](https://img.shields.io/badge/articles-16-orange)](https://blog.csdn.net/2501_93881005/category_13211941.html)
[![Verified](https://img.shields.io/badge/verified-64%2F65%20runnable-brightgreen)](chapters)

---

## English

### Overview

This repository holds every code snippet from the column *Mathematical Modeling × AI: From Classic Models to Intelligent Methods*. The column walks from competition-style modeling (evaluation, prediction, optimization, simulation) to modern machine learning, and each article ends with an **"AI perspective"** section that connects the classical model to its modern counterpart — least squares to loss functions, entropy weight to information gain, the logistic curve to the sigmoid, PCA to autoencoders, and the perceptron to backpropagation.

Each snippet is self-contained: it carries its own imports and data, runs in a few seconds, and prints exactly the numbers quoted in the corresponding article. Files are extracted verbatim from the published text, so the code and the prose never drift apart.

| # | Chapter | Topic | Code |
|---|---------|-------|------|
| 01 | Modeling Workflow | From a problem statement to a finished paper | — |
| 02 | Modeling Trends | Where mathematical modeling is heading | — |
| 03 | Model and Algorithm Map | A global map of models and algorithms | — |
| 04 | Toolchain and LaTeX | NumPy / Pandas / SciPy / Matplotlib / scikit-learn / PyTorch + LaTeX | [8 scripts](chapters/04-toolchain-and-latex) |
| 05 | Analytic Hierarchy Process | Judgment matrix, eigenvector weights, consistency ratio | [5 scripts](chapters/05-ahp) |
| 06 | Entropy Weight and TOPSIS | Data-driven evaluation of five cities | [3 scripts](chapters/06-entropy-topsis) |
| 07 | Linear Regression and Regularization | Normal equation, overfitting, ridge and LASSO | [4 scripts](chapters/07-linear-regression) |
| 08 | Linear Programming | Simplex, vertex enumeration, shadow prices | [3 scripts](chapters/08-linear-programming) |
| 09 | Logistic Regression | Gradient descent from scratch, thresholds, metrics | [5 scripts](chapters/09-logistic-regression) |
| 10 | Monte Carlo | Newsvendor model, VaR/CVaR, variance reduction | [4 scripts](chapters/10-monte-carlo) |
| 11 | Cellular Automata | Forest-fire percolation, NaSch traffic flow | [3 scripts](chapters/11-cellular-automata) |
| 12 | K-Means and GMM | Lloyd's algorithm, EM, BIC model selection | [5 scripts](chapters/12-kmeans-gmm) |
| 13 | PCA | Eigen-decomposition vs SVD, denoising, linear autoencoder | [5 scripts](chapters/13-pca) |
| 14 | Decision Tree and Random Forest | Hand-written CART, depth, variance, feature importance | [5 scripts](chapters/14-decision-tree-random-forest) |
| 15 | Support Vector Machine | Dual QP, soft margin, kernel trick, hand-written RBF SVM | [5 scripts](chapters/15-svm) |
| 16 | Neural Network and Backpropagation | Perceptron, backprop, vanishing gradients, width | [5 scripts](chapters/16-neural-network-backprop) |
| 17 | Convolutional Neural Network | Local connectivity, weight sharing, receptive field | [5 scripts](chapters/17-cnn) |

Chapters 01–03 are conceptual and contain no code.

### Repository Structure

```
math-modeling-ai-column-code/
├── chapters/
│   ├── 04-toolchain-and-latex/           NumPy / Pandas / SciPy / Matplotlib / sklearn / PyTorch snippets
│   │   ├── 2_1_numpy_basics.py
│   │   ├── ...
│   │   └── data.csv                      Sample table used by the Pandas and pipeline snippets
│   ├── 05-ahp/                           AHP weights, consistency check, job-selection case, AHP vs SHAP
│   ├── 06-entropy-topsis/                Entropy weight + TOPSIS on five cities
│   ├── 07-linear-regression/             Normal equation, overfitting, standardisation, ridge/LASSO
│   ├── 08-linear-programming/            linprog, vertex enumeration, shadow prices, graphical method
│   ├── 09-logistic-regression/           Data generation, hand-written GD, sklearn, threshold sweep
│   ├── 10-monte-carlo/                   Newsvendor, VaR/CVaR, variance reduction, convergence
│   ├── 11-cellular-automata/             Forest fire, NaSch traffic flow, visualisation
│   ├── 12-kmeans-gmm/                    K-Means from scratch, initialisation, EM, BIC
│   ├── 13-pca/                           Eigen/SVD, digits, denoising, linear autoencoder
│   ├── 14-decision-tree-random-forest/   CART from scratch, depth, bagging, feature importance
│   ├── 15-svm/                           Dual QP, soft margin, kernel trick, RBF SVM
│   ├── 16-neural-network-backprop/       Perceptron vs MLP, backprop, vanishing gradients, width
│   └── 17-cnn/                           Hand-written conv2d, edge kernels, equivariance, receptive field
├── tools/
│   └── sync.py                           Re-extract snippets from the article sources and publish
├── requirements.txt
├── LICENSE
└── README.md
```

Every file starts with a short header naming the article, the section and the original link, so a snippet can always be traced back to its article.

### Requirements

```bash
pip install -r requirements.txt
```

Python 3.9+; `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`. `torch` is optional and only used by one toolchain snippet. Chinese labels in the figures use the `SimHei` font, which ships with Windows; on other systems replace it with an installed CJK font.

### Getting Started

Each script is standalone — run it directly:

```bash
python chapters/15-svm/6_1_dual_qp_svm.py
python chapters/16-neural-network-backprop/6_2_backprop_from_scratch.py
```

Plotting scripts write a PNG into the working directory, so generated images are ignored by Git. The Pandas snippets read `data.csv` from their own folder; run them from inside that folder.

### Verification

All 65 snippets were checked end to end (Python 3.13, NumPy 2.4, scikit-learn 1.9, headless Matplotlib). 64 of them run to completion with the packages in `requirements.txt`, and the numbers they print match the tables and figures in the articles — for example, the hand-written CART reaches `0.8583` test accuracy against sklearn's `0.8667`, the RBF SVM duality is verified against `scipy.optimize.minimize`, and the two-layer network backpropagates with a maximum relative gradient error of `1.71e-09`. The remaining snippet is a PyTorch tensor demo, syntax-checked but not executed here because `torch` is not part of the base environment.

The toolchain snippets in chapter 04 are API cheat sheets in the original article; a small, clearly marked data preamble was added so that they also run here. The article code itself is unchanged.

### Notes and Limitations

- Snippets reproduce the article text exactly; they are teaching code, not production libraries.
- Random seeds are fixed everywhere, so results are reproducible on the same library versions.
- Figures are regenerated locally and are not committed; the article images live on CSDN.

### License

[MIT](LICENSE)

---

## 中文

### 一、项目简介

本仓库收录专栏 **《数学建模 × AI：从经典模型到智能方法》** 的全部代码。专栏从竞赛常用的评价、预测、优化、仿真类模型讲起，一路走到机器学习与深度学习，每篇末尾的**「AI 视角」**小节负责把经典模型和现代方法接上：最小二乘接损失函数、熵权法接信息增益、S 曲线接 sigmoid、PCA 接自编码器、感知机接反向传播。

每个脚本都是自包含的：自带 import 与数据，几秒内跑完，打印出的数字与文章中引用的数字逐字一致。代码从已发布的文章中直接抽取，因此正文与代码不会脱节。

| 篇号 | 章节 | 主题 | 代码 |
|:---:|:---|:---|:---|
| 01 | 建模全流程 | 从一道题到一篇论文 | — |
| 02 | 出题趋势 | 数模在往哪走 | — |
| 03 | 模型与算法地图 | 数模知识全局导航 | — |
| 04 | 工具链与 LaTeX | NumPy / Pandas / SciPy / Matplotlib / scikit-learn / PyTorch + LaTeX | [8 个脚本](chapters/04-toolchain-and-latex) |
| 05 | 层次分析法 AHP | 判断矩阵、特征向量权重、一致性检验 | [5 个脚本](chapters/05-ahp) |
| 06 | 熵权法与 TOPSIS | 五座城市的客观评价 | [3 个脚本](chapters/06-entropy-topsis) |
| 07 | 线性回归与正则化 | 正规方程、过拟合、岭回归与 LASSO | [4 个脚本](chapters/07-linear-regression) |
| 08 | 线性规划与单纯形法 | 顶点枚举、影子价格、图解法 | [3 个脚本](chapters/08-linear-programming) |
| 09 | 逻辑回归 | 手写梯度下降、阈值敏感性、分类指标 | [5 个脚本](chapters/09-logistic-regression) |
| 10 | 蒙特卡洛 | 报童模型、VaR/CVaR、方差缩减 | [4 个脚本](chapters/10-monte-carlo) |
| 11 | 元胞自动机 | 森林火灾逾渗、NaSch 交通流 | [3 个脚本](chapters/11-cellular-automata) |
| 12 | K-Means 与 GMM | Lloyd 算法、EM、BIC 选 K | [5 个脚本](chapters/12-kmeans-gmm) |
| 13 | PCA 主成分分析 | 特征值分解 vs SVD、降噪、线性自编码器 | [5 个脚本](chapters/13-pca) |
| 14 | 决策树与随机森林 | 手写 CART、深度、方差、特征重要性 | [5 个脚本](chapters/14-decision-tree-random-forest) |
| 15 | 支持向量机 | 对偶 QP、软间隔、核技巧、手写 RBF SVM | [5 个脚本](chapters/15-svm) |
| 16 | 神经网络与反向传播 | 感知机、反向传播、梯度消失、宽度 | [5 个脚本](chapters/16-neural-network-backprop) |
| 17 | 卷积神经网络 | 局部连接、权值共享、感受野、池化 | [5 个脚本](chapters/17-cnn) |

第 01–03 篇为概念与地图类文章，不含代码。

### 二、目录结构

```
math-modeling-ai-column-code/
├── chapters/                             按篇号分目录，每个 .py 对应文章中的一个小节
│   ├── 04-toolchain-and-latex/           工具链速查 + 论文求解示例（含 data.csv）
│   ├── 05-ahp/                           AHP 权重、一致性检验、选工作案例、AHP 与 SHAP 对照
│   ├── 06-entropy-topsis/                熵权 + TOPSIS 完整流程
│   ├── 07-linear-regression/             正规方程、过拟合、标准化、岭回归与 LASSO
│   ├── 08-linear-programming/            linprog、顶点枚举、影子价格、图解法
│   ├── 09-logistic-regression/           数据生成、手写梯度下降、sklearn 对照、阈值扫描
│   ├── 10-monte-carlo/                   报童模型、VaR/CVaR、方差缩减、收敛速度
│   ├── 11-cellular-automata/             森林火灾、NaSch 交通流、结果可视化
│   ├── 12-kmeans-gmm/                    手写 K-Means、初始化敏感性、EM、BIC
│   ├── 13-pca/                           特征值/SVD、手写数字、降噪、线性自编码器
│   ├── 14-decision-tree-random-forest/   手写 CART、深度实验、集成方差、特征重要性
│   ├── 15-svm/                           对偶 QP、软间隔、核技巧、RBF SVM
│   ├── 16-neural-network-backprop/       感知机 vs 单隐层、手写反传、梯度消失、宽度实验
│   └── 17-cnn/                           手写卷积、边缘核、平移等变、感受野与池化
├── tools/
│   └── sync.py                           从文章源文件重新抽取代码并发布
├── requirements.txt
├── LICENSE
└── README.md
```

每个脚本开头都有一段注释，写明所属篇号、文章标题、对应小节与原文链接，方便从代码回到文章。

### 三、运行方法

**环境**

```bash
pip install -r requirements.txt
```

Python 3.9 以上，依赖 `numpy`、`pandas`、`scipy`、`scikit-learn`、`matplotlib`。`torch` 为可选项，仅工具链篇的一个片段用到。图中中文使用 `SimHei` 字体（Windows 自带），其他系统请替换为本机已安装的中文字体。

**直接运行任意脚本**

```bash
python chapters/15-svm/6_1_dual_qp_svm.py
python chapters/16-neural-network-backprop/6_2_backprop_from_scratch.py
```

画图脚本会在当前目录生成 PNG，已被 `.gitignore` 忽略。Pandas 与流程示例依赖同目录下的 `data.csv`，需在该目录内运行。

### 四、验证结果

仓库内 65 个代码片段全部核对过（Python 3.13、NumPy 2.4、scikit-learn 1.9、Matplotlib 无界面后端），其中 64 个用 `requirements.txt` 里的依赖即可跑通，打印结果与文章中的数值表逐字一致。例如：手写 CART 的测试准确率 `0.8583` 与 sklearn 的 `0.8667` 对照；RBF 核 SVM 的对偶解与 `scipy.optimize.minimize` 的解互相验证；两层网络的手写反向传播与数值梯度最大相对误差 `1.71e-09`。剩下 1 个是 PyTorch 张量与自动微分示例，仅做了语法检查，本机未安装 `torch`。

第 04 篇的工具链片段在原文中是 API 速查写法，仓库内为其补了一小段变量未定义时所需的前置数据（已用注释标出），正文代码未做任何改动。

### 五、说明与限制

- 代码与文章正文逐字对应，定位是教学代码，不是生产级库。
- 所有随机种子均已固定，在相同依赖版本下结果可复现。
- 图片由脚本在本地生成，未提交到仓库；文章配图发布在 CSDN。

### 六、许可证

[MIT](LICENSE)
