# NumPy OpenCLIP：ViT-B/32 图文双向检索

> Python 程序设计课程大作业 · 用纯 NumPy 完成真实 OpenCLIP ViT-B/32 的图像塔和文本塔前向推理，并实现“文字找图片”与“图片找 caption”的双向检索。
>
> 仓库地址：https://github.com/baiya12/openclip-numpy
>
> 模型权重：[GitHub Release · v1.0](https://github.com/baiya12/openclip-numpy/releases/tag/v1.0)
>
> 实验报告：[PDF](docs/report.pdf) · [LaTeX 源文件](docs/report.tex)
>
> 口头汇报：[PPT](docs/FinalProject_OpenCLIP_汇报_任惠庆.pptx) · [PDF 预览](docs/FinalProject_OpenCLIP_汇报_任惠庆.pdf)
>
> 逐行注释版：[annotated/README.md](annotated/README.md)
>
> 零基础带读：[beginner/README.md](beginner/README.md) · [基础语法对照](beginner/BASIC_TRANSLATION.md) · [老师提问速答](beginner/TEACHER_QA.md)

![双塔结构与双向检索](docs/figs/architecture.png)

## 结果速览

- 完成了课程框架中的 **9 个练习、45 个空白步骤**，核心代码中没有 `NotImplementedError`。
- 模型数学只使用 NumPy、Python 标准库和 Pillow 读写图片；没有调用 PyTorch、`open_clip`、SciPy、`ftfy` 等推理库。
- 10 组图文特征与教师 FP32 参考值一致：图像嵌入最大绝对误差 **4.54×10⁻⁷**，文本嵌入最大绝对误差 **2.31×10⁻⁷**。
- 10 个精选检索样例 **10/10** 排在第一（5 个文字→图片 + 5 个图片→文字；只说明代码与参考值对齐，不代表 20,000 条库上的总体准确率）。
- 10 对样例上的对称 CLIP loss：**1.292×10⁻⁵**。
- 在当前 CPU 环境、单条推理方式下：图像编码约 **0.34 s/张**，文本编码约 **0.33 s/条**，模型加载约 **0.59 s**。

| 检查项 | 结果 |
| --- | --- |
| 图像/文本嵌入与教师参考值 | PASS |
| 对称 CLIP loss | PASS，1.2921942248535493×10⁻⁵ |
| 文字→图片（T2I-01 至 T2I-05） | 5/5 |
| 图片→文字（I2T-01 至 I2T-05） | 5/5 |

## 项目做什么

CLIP 把一张图和一段文字分别编码成同一个 512 维空间中的向量。向量做了 L2 归一化后，点积就是余弦相似度。对一组图片和一组文本，可得到相似度矩阵

$$
S = X_{\text{image}} X_{\text{text}}^\top,\qquad S_{ij}=\cos(x_i,t_j).
$$

- **文字→图片**：固定文本向量 $t_j$，按第 $j$ 列从大到小排序图片。
- **图片→文字**：固定图像向量 $x_i$，按第 $i$ 行从大到小排序文本。
- **训练目标（作业中实现其计算）**：对每一行、每一列分别做交叉熵，再对两个方向取平均：

$$
\mathcal{L}=\frac{1}{2}\left[
\frac{1}{B}\sum_i -\log\frac{e^{s_i S_{ii}}}{\sum_j e^{s_i S_{ij}}}
+
\frac{1}{B}\sum_i -\log\frac{e^{s_i S_{ii}}}{\sum_j e^{s_i S_{ji}}}
\right],
$$

其中 $s_i=\exp(\text{logit\_scale})$。本项目的权重已完成微调，`logit_scale≈4.60517`，对应温度约 0.01，因此 10 对样例上的 loss 很小。

## 模型结构

| 部分 | 配置 |
| --- | --- |
| 模型 | OpenCLIP ViT-B/32，微调权重，FP32 |
| 参数量 | 151,277,313 |
| 图像输入 | 224×224 RGB，7×7 个 32×32 patch，加 1 个 CLS token |
| 图像塔 | 12 层、宽度 768、12 头、MLP 宽度 3072 |
| 文本输入 | 77 个 BPE token ID，SOT=49406，EOT=49407，PAD=0 |
| 文本塔 | 12 层、宽度 512、8 头、MLP 宽度 2048，因果注意力 |
| 共享嵌入 | 图像 `768→512`，文本 `512→512`，均做 L2 归一化 |
| 输出 | 图像 `[B,512]`，文本 `[B,512]`，余弦相似度矩阵 `[N,M]` |

图像塔的线性层权重原布局是 `[out,in]`，所以矩阵乘法要写 `x @ W.T + b`；最后的 `visual.proj` 和 `text_projection` 布局是 `[in,out]`，直接做 `x @ W`，不能转置。

### 九处补全

| 练习 | 所在位置 | 实现要点 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | `[B,3,224,224] → [B,3,7,32,7,32] → [B,7,7,3,32,32] → [B,49,3072]` |
| TODO-02 | `MultiHeadAttention.split_heads` | `[B,L,D] → [B,L,H,64] → [B,H,L,64]` |
| TODO-03 | `MultiHeadAttention.__call__` | Q/K/V 投影、缩放点积、因果掩码、稳定 softmax、拼接多头、输出投影 |
| TODO-04 | `TransformerBlock.__call__` | Pre-LN + 注意力残差 + MLP 残差 |
| TODO-05 | `ImageEncoder.embed` | patch 投影、拼接 CLS、加位置编码 |
| TODO-06 | `ImageEncoder.__call__` | 12 层编码、取 CLS、LayerNorm、投影、L2 归一化 |
| TODO-07 | `TextEncoder.__call__` | 12 层因果编码、取首个 EOT、投影、L2 归一化 |
| TODO-08 | `CLIP.similarity` | 归一化向量点积得到 `[N,M]` 余弦矩阵 |
| TODO-09 | `CLIP.contrastive_loss` | 两个方向的稳定交叉熵，取平均返回 Python 标量 |

更详细的逐题讲解、张量形状推导和课堂汇报提纲见 [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md)。

## 快速开始

### 1. 环境

测试环境：Windows、Python 3.12、NumPy 2.3.5、Pillow 12.3.0、CPU。项目不依赖 GPU。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. 下载模型权重

权重已作为 GitHub Release 资产发布，不需要通过普通 git 拉取 613 MB 的大文件。推荐运行仓库内的下载脚本：

```powershell
python download_weights.py
```

脚本会从 [v1.0 Release](https://github.com/baiya12/openclip-numpy/releases/tag/v1.0) 下载 `openclip.npz` 到仓库根目录，下载完成后校验文件大小和 SHA-256。也可以手动下载后放到与 `test.py` 同级的根目录：

```text
openclip-numpy/
├── openclip.npz     ← 来自 v1.0 Release，约 613 MB
├── test.py
└── ...
```

文件的 SHA-256 应为：

```text
462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd
```

**为什么权重不放在普通的 git 提交里？** `openclip.npz` 为 613,030,292 字节，超过 GitHub 单文件 100 MB 的硬上限，因此改用 Release 资产分发。`.gitignore` 已忽略 `/openclip.npz`，避免误提交：

- 运行 `python download_weights.py` 自动下载并校验；
- 或者从 [v1.0 Release](https://github.com/baiya12/openclip-numpy/releases/tag/v1.0) 手动下载 `openclip.npz`；
- Release 同时提供 `openclip.npz.sha256`，仓库根目录也保存了同一份校验值。

### 3. 运行

```powershell
# 数值对齐检查 + 5 个 T2I + 5 个 I2T 精选样例
python test.py --check

# 任意文字查询：输出最匹配图片的路径
python test.py --text "a panda relaxing at the Chengdu Research Base"

# 任意本地图片查询：输出最匹配的 caption 与 headline
python test.py --image "demo_data/images/n24_0008f3ae-3f53-53e7-8439-163c0024c186.jpg"

# 连续交互：直接输入文字或图片路径，输入 q 退出
python test.py --interactive
```

也可以把检索结果导出到目录：

```powershell
python test.py --text "a panda relaxing at the Chengdu Research Base" --output results_run
```

`--output` 会按名次保存 `01.jpg`、`01.txt`、`results.json` 等文件。`results/` 中已保存本次运行的检查日志与数值记录。

## 示例结果

![示例检索](docs/figs/retrieval_demo.png)

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── download_weights.py      # 从 GitHub Release 下载权重并校验 SHA-256
├── openclip.npz.sha256      # 权重校验值
├── clip.py                  # 加载权重、相似度、对称 CLIP loss、排序
├── image_encoder.py         # LayerNorm、MHA、TransformerBlock、ViT 图像塔
├── text_encoder.py          # 文本塔、EOT 池化
├── preprocess_image.py      # 最短边缩放 + 中心裁剪 + 标准化（课程提供）
├── preprocess_text.py       # 字节级 BPE（课程提供）
├── test.py                  # 检查、检索、交互入口（课程提供）
├── demo_data/               # 10 张示例图片、文本、cases.json、教师参考向量
├── annotated/               # 单独的逐行注释学习副本（不影响正式代码）
├── beginner/                # 给 Python 初学者的语法桥、代码带读与老师问答
├── docs/
│   ├── report.pdf           # 实验报告 PDF（10 页，含封面与批阅页）
│   ├── report.tex           # LaTeX/XeLaTeX 源文件
│   ├── FinalProject_OpenCLIP_汇报_任惠庆.pptx  # 口头汇报 PPT（7 页，含讲稿备注）
│   ├── FinalProject_OpenCLIP_汇报_任惠庆.pdf   # PPT 的 PDF 预览
│   ├── STUDY_GUIDE.md       # 逐步讲解与汇报提纲
│   ├── ORAL_REPORT.md       # 4 分钟口头报告讲稿、关键代码追问与 Q&A
│   └── figs/                # 架构图、检索示意图
└── results/                 # 本次运行输出、误差与逐样例结果
```

## 复现实验

```powershell
python test.py --check
```

本次保存的运行结果在 [results/check_output.txt](results/check_output.txt)，数值误差与 loss 在 [results/metrics.json](results/metrics.json)。

## 已知边界

1. 课程原始 20,000 条完整图库与 `datasets/`、教师完整特征不在此仓库中，默认只验证 10 条 curated 样例；`--full-gallery` 需要另行恢复完整数据集。
2. 10/10 是课程给定的精选样例，不是总体召回率。要报告总体效果，应在完整图库上按 Recall@1/5/10 统计。
3. 纯 NumPy 实现按单张图片/单条文本循环推理，适合理解计算过程，不是面向大规模在线服务的优化实现；可进一步用批处理、缓存和多线程矩阵乘法加速。
4. 权重和 BPE 词表来自课程提供的实际 OpenCLIP 模型；代码仅补齐课程骨架中的 TODO，未修改模型结构或数值。

## 参考

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021.
- Ilharco et al., *OpenCLIP*, 2021. https://github.com/mlfoundations/open_clip
