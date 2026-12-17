# 逐行注释版代码

这个目录是**单独的学习副本**：每个文件都保留原项目的代码逻辑，只增加了中文逐行注释，方便对照理解。**运行项目请使用仓库根目录的同名文件**；这里的副本不参与 `test.py` 的正式运行。

> 如果你现在只熟悉变量、`if`、`for`、函数和列表，看到 `class`、`self`、`np`、`axis` 还会发懵，建议先读 [零基础带读](../beginner/README.md)，再读本目录。

## 文件作用与阅读顺序

建议按下面的顺序阅读，从输入预处理到最终检索：

| 顺序 | 文件 | 一句话作用 | 对应课程练习 |
| --- | --- | --- | --- |
| 1 | [preprocess_image.py](preprocess_image.py) | 把任意图片缩放、中心裁剪、归一化成 `[1,3,224,224]` | 课程提供 |
| 2 | [image_encoder.py](image_encoder.py) | patch 切分、多头注意力、TransformerBlock、ViT 图像塔 | TODO-01 至 TODO-06 |
| 3 | [preprocess_text.py](preprocess_text.py) | 文本清理、字节级 BPE、SOT/EOT、77 长度截断 | 课程提供 |
| 4 | [text_encoder.py](text_encoder.py) | 12 层因果 Transformer、EOT 池化、投影与 L2 归一化 | TODO-07 |
| 5 | [clip.py](clip.py) | 相似度矩阵、对称 CLIP loss、排序 | TODO-08、TODO-09 |
| 6 | [test.py](test.py) | 加载图库、检索入口、交互模式、数值检查 | 课程提供 |
| 7 | [download_weights.py](download_weights.py) | 从 GitHub Release 下载权重并校验 SHA-256 | 本项目新增 |

## 整体数据流

```text
图片路径
  └─ PreprocessImage ──> [1,3,224,224] ──> ImageEncoder ──> [1,512] 单位向量 ─┐
                                                                              ├─ CLIP.similarity ──> [N,M] 分数矩阵 ──> rank
文本字符串                                                                     │
  └─ PreprocessText ──> [1,77] int64 ──> TextEncoder ──> [1,512] 单位向量 ──┘
```

本目录每个文件顶部的注释块都会说明该文件负责哪一段；代码行上方的注释说明“这一行做什么”，需要特别注意的数值稳定性、权重转置和形状变化也会单独指出。

## 与根目录代码的关系

- 文件名、函数名、参数和逻辑与根目录同名文件一致；
- 只增加或调整了注释，不改变可执行代码；
- 根目录的正式代码仍然保持课程作业提交时的结构。

## 运行

阅读时不需要运行。如果确实想执行这个副本，需要把它和 `demo_data/`、模型权重 `openclip.npz` 放在同一目录，或直接使用仓库根目录的代码。

## 校验

- 注释版的 7 个 Python 文件与根目录原文件的 AST（抽象语法树）完全一致，说明只增加了注释，没有改动执行逻辑；
- 把注释版复制到临时目录并配齐 `demo_data/` 和权重后，运行 `test.py --check` 仍然通过 10/10 精选样例。

更宏观的讲解、公式推导和 4 分钟汇报提纲见：

- [STUDY_GUIDE.md](../docs/STUDY_GUIDE.md)
- [ORAL_REPORT.md](../docs/ORAL_REPORT.md)
