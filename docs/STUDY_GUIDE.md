# 逐步讲解与课堂汇报提纲

这份文档对应仓库中的实际实现，目标有两个：

1. 把“补齐 45 个空白步骤”拆成可以讲清楚的计算过程；
2. 给出一次约 8–10 分钟课堂汇报的讲稿骨架，以及老师可能追问的问题。

> 先记住一个总原则：这份作业不是训练 CLIP，而是**用 NumPy 复现已经微调好的 OpenCLIP ViT-B/32 的前向计算**，再用输出向量做检索。数据预处理、LayerNorm、GELU、BPE、权重加载和测试代码是课程提供的，需要补的是图像塔、文本塔和损失函数里的 45 个步骤。

---

## 1. 项目全貌

输入分成两路：

- 图片：`[B, 3, 224, 224]` 的 float32 数组；
- 文本：原始字符串经 BPE 变成 `[B, 77]` 的 int64 token ID，SOT=49406，EOT=49407，PAD=0。

两路经过各自 12 层 Transformer 后，都变成 `[B, 512]` 的 L2 归一化向量。图像向量和文本向量做矩阵乘法，就得到余弦相似度矩阵。对每一列排序是文字找图片；对每一行排序是图片找文字。

权重文件 `openclip.npz` 包含 302 个浮点张量和原始 BPE merges，模型约 151.28M 参数，FP32。它不是需要用本项目训练出来的，而是教师项目微调后的 checkpoint。因此：

- 不需要优化器、反向传播、训练循环；
- 不需要下载预训练权重或配置文件；
- 只需要严格按 checkpoint 的布局完成前向计算。

项目文件分工如下：

| 文件 | 作用 | 谁写的 |
| --- | --- | --- |
| `preprocess_image.py` | 最短边等比缩放、中心裁剪 224×224、减均值除标准差（OpenCLIP 常数） | 课程提供 |
| `preprocess_text.py` | HTML/Unicode 清理、BPE、SOT/EOT、截断到 77、右侧补 PAD | 课程提供 |
| `image_encoder.py` | LayerNorm、多头注意力、TransformerBlock、ViT 图像塔 | 补 TODO-01 至 TODO-06 |
| `text_encoder.py` | 文本嵌入和文本塔，取 EOT 作为整段文本表示 | 补 TODO-07 |
| `clip.py` | 相似度、对称对比损失、排序 | 补 TODO-08、TODO-09 |
| `test.py` | 数值检查、检索命令、交互式入口 | 课程提供 |

---

## 2. 第一步：看懂形状，先不动手写公式

这份作业里大多数错误最后都会表现成形状不匹配，所以先把所有关键形状写下来：

```text
图像输入                          [B, 3, 224, 224]
切 32×32 patch                     [B, 3, 7, 32, 7, 32]
调整成 patch 优先                  [B, 7, 7, 3, 32, 32]
展平 49 个 patch                   [B, 49, 3072]
patch 线性投影                     [B, 49, 768]
拼接 CLS + 学习位置编码            [B, 50, 768]
12 层图像 Transformer              [B, 50, 768]
取 CLS + LayerNorm + 投影          [B, 512]
L2 归一化                          [B, 512]

文本 token IDs                     [B, 77]
词嵌入 + 位置编码                  [B, 77, 512]
12 层因果 Transformer              [B, 77, 512]
取每条的 EOT + 投影                [B, 512]
L2 归一化                          [B, 512]

相似度矩阵 S = X_img @ X_txt.T      [N, M]
```

注意，`Batch` 维度可以变，但序列长度和特征宽度基本固定。图像塔和文本塔最大的区别是：

|  | 图像塔 | 文本塔 |
| --- | --- | --- |
| token 数 | 50（49 patch + 1 CLS） | 77（含 SOT/EOT/PAD） |
| 宽度 | 768 | 512 |
| 头数 | 12 | 8 |
| 每头维度 | 64 | 64 |
| MLP 宽度 | 3072 = 4×768 | 2048 = 4×512 |
| 注意力可见性 | 全部可见 | 因果掩码，只能看当前位置及之前 |
| 取哪个 token | 第 0 个 CLS | 第一个 EOT |
| 最后投影 | `768 → 512`，权重 `[768,512]` | `512 → 512`，权重 `[512,512]` |

每头维度都是 64，这不是巧合：`768/12 = 64`，`512/8 = 64`。后面算注意力时共同除以 `sqrt(64)`。

---

## 3. 第二步：图像预处理和 patch 切分（TODO-01）

### 3.1 预处理

`preprocess_image.py` 已经完整给出：

1. 取短边缩放到 224，长边等比缩放；
2. 在长边上居中裁剪 224×224；
3. 转成 RGB，像素除以 255；
4. `HWC → CHW`；
5. 用 OpenCLIP 的均值和标准差做标准化；
6. 最前面加 batch 维。

最终得到 `[1, 3, 224, 224]` 的 float32 数组。

### 3.2 patchify 的四行代码

```python
batch = images.shape[0]
patches = images.reshape(batch, 3, 7, 32, 7, 32)
patches = patches.transpose(0, 2, 4, 1, 3, 5)
return patches.reshape(batch, 49, 3 * 32 * 32)
```

为什么要先 `reshape` 再 `transpose`？

- 224 = 7×32，所以每张图可以看成 7×7 个 32×32 的小块；
- reshape 后，轴 2 和轴 3 分别是 patch 的行、行内像素；轴 4 和轴 5 分别是 patch 的列、列内像素；
- transpose 把 patch 的行列移到前面，变成 `[B, 7,7,3,32,32]`；
- 最后把 7×7 合并成 49，把 3×32×32 合并成 3072。

patch 的顺序必须是原始 ViT 的 row-major（先从左到右遍历一行 patch，再换到下一行 patch），否则 patch 与位置编码对不上。`visual.conv1.weight` 原形状是 `[768, 3, 32, 32]`，课程代码把它 reshape 成 `[768, 3072]`。因为原矩阵是 `[out, in]`，线性投影要写：

```python
patches @ self.patch_weight.T      # [B,49,3072] @ [3072,768] → [B,49,768]
```

---

## 4. 第三步：多头注意力（TODO-02、TODO-03）

### 4.1 拆头

输入 `x` 是 `[B,L,D]`，D=768 或 512，头数 H=12 或 8，每头维度 `d=64`：

```python
split = x.reshape(batch, tokens, self.heads, self.head_dim)
return split.transpose(0, 2, 1, 3)
```

结果是 `[B,H,L,64]`。把 H 移到 L 前面，是因为后面要对每个头单独做注意力，而 NumPy 的矩阵乘法最后两个轴可以自然批量完成。

### 4.2 QKV 投影和切片

```python
qkv = x @ self.qkv_weight.T + self.qkv_bias
q = qkv[:, :, :self.width]
k = qkv[:, :, self.width:2 * self.width]
v = qkv[:, :, 2 * self.width:]
```

`in_proj_weight` 是 `[3D, D]`，`qkv_bias` 是 `[3D]`。投影后得到 `[B,L,3D]`，再沿最后一维切成三份 `[B,L,D]`。这里必须用 `weight.T`，因为 PyTorch 的 Linear 权重布局是 `[out,in]`。

### 4.3 缩放点积

每个头内：

```text
Q: [B,H,L,64]
K.T: [B,H,64,L]
S = Q @ K.T / sqrt(64): [B,H,L,L]
```

除以 `sqrt(64)=8` 的作用是防止 dot product 随着维度增大而数值变大，避免 softmax 过早进入饱和区。

### 4.4 因果掩码

文本塔需要 causal。代码对每个 query 位置 `i`，把 key 位置 `i+1` 以后的分数设成 `-1e9`：

```python
if causal:
    for query in range(x.shape[1]):
        scores[:, :, query, query + 1:] = -1e9
```

这样 softmax 之后那些位置的权重近似 0。一个容易混淆的地方是：

- 本模型**没有 padding-key mask**；
- 只有因果掩码；
- 但因果掩码已经足够保证 EOT 不会看到 EOT 后面的 PAD，因为 EOT 在自己的位置，它只能看到 0 到它自己。

### 4.5 稳定 softmax 和输出

```python
row_max = scores.max(axis=-1, keepdims=True)
weights = np.exp(scores - row_max)
weights = weights / weights.sum(axis=-1, keepdims=True)
context = weights @ v
```

先减去每行最大值，不会改变 softmax 的结果，但能避免 `exp` 溢出。然后：

```python
context = context.transpose(0, 2, 1, 3).reshape(x.shape)
return context @ self.out_weight.T + self.out_bias
```

`[B,H,L,64] → [B,L,H,64] → [B,L,D]`，最后过输出投影。

---

## 5. 第四步：Transformer Block 和图像塔（TODO-04 至 TODO-06）

### 5.1 Pre-LN 残差结构

```python
normalized = self.norm1(x)
x = x + self.attention(normalized, causal=causal)

normalized = self.norm2(x)
hidden = normalized @ self.fc1_weight.T + self.fc1_bias
hidden = self.gelu(hidden)
x = x + hidden @ self.fc2_weight.T + self.fc2_bias
```

这是 Pre-LN：先把输入归一化，再送进注意力和 MLP，残差连接保留未归一化的 `x`。它比 Post-LN 更容易稳定训练。

MLP 的两层是：

```text
[B,L,D] → [B,L,4D] → GELU → [B,L,D]
```

`fc1_weight` 是 `[4D,D]`，`fc2_weight` 是 `[D,4D]`，所以两层都要转置。GELU 是课程提供的精确 erf 版本，和通常的 tanh 近似略有区别；这里直接用提供的实现即可。

### 5.2 图像塔的完整流程

```python
patches = self.patchify(images)
patches = patches @ self.patch_weight.T
cls = np.tile(self.cls, (images.shape[0], 1, 1))
tokens = np.concatenate([cls, patches], axis=1) + self.position

x = self.pre_norm(tokens)
for block in self.blocks:
    x = block(x, causal=False)
x = x[:, 0, :]
x = self.post_norm(x) @ self.projection
lengths = np.sqrt((x * x).sum(axis=-1, keepdims=True))
lengths[lengths < 1e-12] = 1e-12
return x / lengths
```

几个细节：

- CLS 是 `[1,1,768]`，用 `np.tile` 复制成 `[B,1,768]`，再拼到 patch 序列最前面；
- `position` 是 `[50,768]`，直接广播加到 `[B,50,768]`；
- 图像塔用 `causal=False`，50 个 token 互相全部可见；
- 只取第 0 个 token（CLS）作为整张图的表示；
- `visual.proj` 已经按 `[in,out]` 存，所以 `x @ self.projection`，**不转置**；
- L2 归一化把向量长度变成 1，之后的点积就是余弦相似度；除零保护用 `1e-12`。

---

## 6. 第五步：文本塔（TODO-07）

文本预处理已在 `preprocess_text.py` 完成，关键点：

1. 清理 HTML、Unicode、引号、连字；
2. 自己做 byte-level BPE，词表大小 49,408；
3. 每条序列格式是 `[SOT, ...BPE ids..., EOT]`；
4. 超过 77 就截断，并强制第 77 个位置为 EOT；
5. 不足 77 的部分补 PAD=0。

文本塔主体：

```python
x = self.embed(tokens)              # [B,77,512]
for block in self.blocks:
    x = block(x, causal=True)
x = self.post_norm(x)

eot = []
for row in tokens:
    for index, token in enumerate(row):
        if token == 49407:
            eot.append(index)
            break

pooled = np.stack([x[index, position] for index, position in enumerate(eot)])
output = pooled @ self.projection
```

最后再按照课程已给出的 L2 归一化返回。

这里为什么取 **EOT** 而不是 CLS？OpenCLIP 的文本塔用每段文本最后一个有效 token（EOT）作为整段表示。代码中的“首个 EOT”也处理了极少数用户文本里本来出现 EOT token 的情况。因为 token ID 最大是 49407，判断直接比较整数即可。

---

## 7. 第六步：相似度与对称对比损失（TODO-08、TODO-09）

### 7.1 余弦相似度矩阵

两个塔的输出都已经是单位向量，所以：

```python
transposed = texts.T              # [M,512] → [512,M]
scores = images @ transposed      # [N,512] @ [512,M] → [N,M]
```

结果 `scores[i,j]` 是第 i 张图和第 j 段文本的余弦相似度。`N` 和 `M` 可以不相同：图库有 N 张图，文本库有 M 条文本。

### 7.2 对称 CLIP loss

对一个 batch 的 B 对配对数据，配对的正确位置在对角线：

```python
scores = self.similarity(images, texts)      # [B,B]
scale = np.exp(self.weights['logit_scale'])  # 约 100
logits = scores * scale                      # temperature = 0.01
```

然后对 `logits` 和 `logits.T` 各做一次按行 softmax 的交叉熵：

```python
for direction in (logits, logits.T):
    row_max = direction.max(axis=1, keepdims=True)
    shifted = direction - row_max
    sums = np.exp(shifted).sum(axis=1)
    row_losses = [math.log(float(total)) - float(shifted[index, index])
                  for index, total in enumerate(sums)]
    losses.append(sum(row_losses) / len(row_losses))

return float(sum(losses) / len(losses))
```

解释：

- `logits` 的第 i 行：固定第 i 张图，在所有文本中找对的第 i 段文本，是 image→text；
- `logits.T` 的第 i 行：固定第 i 段文本，在所有图片中找对的第 i 张图，是 text→image；
- 交叉熵不需要真的构造 one-hot：正确类别的 logit 就是对角元素 `shifted[i,i]`；
- 减去行最大值是数值稳定技巧，`log(sum(exp(shifted))) - shifted[i,i]` 等价于 `-log softmax(i,i)`；
- 两个方向都取平均，得到对称的 CLIP 目标。

本模型微调得很充分，`logit_scale=4.60517`（温度约为 0.01），所以 10 对样例上的 loss 只有 `1.29×10⁻⁵`，并不是程序写错。

---

## 8. 第七步：怎么证明实现是对的

运行：

```powershell
python test.py --check
```

它会做四类检查：

1. 学生代码的 BPE token IDs 与教师参考 `tokens` **完全相等**（`assert_array_equal`）；
2. 学生代码得到的 10 个图像嵌入与教师 FP32 参考 `image_embeddings` 在 `rtol=5e-4, atol=5e-5` 内一致；
3. 文本嵌入同理；
4. 损失是有限非负数，并跑 5 个文字→图片、5 个图片→文字样例，检查 Top-1 是否是期望文章。

本次运行的实际误差：

| 指标 | 数值 |
| --- | --- |
| 图像嵌入最大绝对误差 | 4.5449×10⁻⁷ |
| 文本嵌入最大绝对误差 | 2.3097×10⁻⁷ |
| 对称 CLIP loss | 1.2921942248535493×10⁻⁵ |
| 精选样例 Top-1 | 10/10 |

误差远小于测试容差，说明 patch 顺序、权重转置、注意力掩码、EOT 位置、投影和归一化都对齐了。误差不是 0，是因为 NumPy 与教师参考在浮点累加顺序、矩阵乘法线程上可能有细微差别；FP32 下这是正常的。

---

## 9. 第八步：检索演示怎么讲

### 9.1 最短演示流程

```powershell
python test.py --check
python test.py --text "a panda relaxing at the Chengdu Research Base"
python test.py --image "demo_data/images/n24_0008f3ae-3f53-53e7-8439-163c0024c186.jpg"
```

第一条会输出熊猫图片的路径；第二条会输出：

```text
caption: Alex Mather, left, and Adam Hansmann, co-founders of the subscription-based sports news website, The Athletic, pose for a portrait in their headquarters in San Francisco in 2017.
headline: The Athletic Lays Off 8 Percent of Staff
```

交互模式：

```powershell
python test.py --interactive
```

直接输入文字或图片路径即可，输入 `q` 退出。

### 9.2 演示时重点看什么

- 文字→图片输出的是“最匹配图片的本地路径”；
- 图片→文字输出的是“最匹配的 caption 和 headline”；
- `--check` 输出的 `PASS` 不是“模型总体准确率”，而是“与教师 FP32 参考值和精选样例的检查通过”；
- 不要只说“10/10，所以模型很准”。更准确的说法是：“在课程给的 10 个 curated 样例上，我补齐的数值前向结果与教师参考一致，检索排名也一致；这只是正确性检查，不是 20,000 条总体准确率。”

### 9.3 运行时间

当前 CPU 环境（AMD Ryzen 7 H 260、Python 3.12、NumPy 2.3.5）下，单条循环测试大约：

| 操作 | 时间 |
| --- | --- |
| 加载 `openclip.npz` | 约 0.59 s |
| 单张图像编码 | 约 0.34 s |
| 单条文本编码 | 约 0.33 s |

`test.py` 在导入时设置了 `OPENBLAS_NUM_THREADS=4`。不同机器、不同 BLAS 线程数会有差异，汇报时说明这是“当前实验环境下的近似值”即可。

---

## 10. 第九步：从骨架到完成，实际做了什么

可以按下面这个顺序回顾自己的过程，汇报时也按这个顺序讲最自然：

1. **读 README 和 6 个源文件**：找 `NotImplementedError`，标出 9 个 TODO 和 45 个步骤；
2. **先做 patchify 和 split_heads**：这两个是纯形状变换，最容易先确认张量轴；
3. **补多头注意力和 TransformerBlock**：先让 `[B,L,D]` 进去、`[B,L,D]` 出来；
4. **补图像塔的 embed 和 `__call__`**：跑通图像编码；
5. **补文本塔的 12 层循环、EOT 定位和池化**：注意 causal=True；
6. **补相似度和对比损失**：保持 `[N,M]` 和 `[B,B]` 的语义，使用稳定 softmax；
7. **跑 `test.py --check`**：先用教师参考排错，再跑 10 个检索样例；
8. **补充 README、误差记录、架构图、实验报告和演示数据**。

排查时可以优先问自己：

- 这里应该用 `W` 还是 `W.T`？
- 我有没有把 `[B,L,H,d]` 和 `[B,H,L,d]` 搞反？
- 最后应该取 `[B,0,:]` 还是 EOT 位置？
- 相似度矩阵的每一行、每一列分别代表哪个方向？
- 归一化之后是否还用点积而不是欧氏距离？

---

## 11. 课堂汇报提纲（约 8–10 分钟）

### 开场（30 秒）

“我完成的是 NumPy OpenCLIP ViT-B/32 的图文双向检索。项目不训练模型，而是用纯 NumPy 复现微调好的权重前向计算；我补齐了课程骨架里的 9 个练习、45 个步骤，最后在 10 个精选样例上 10/10，并且与教师 FP32 参考的特征最大误差不到 5×10⁻⁷。”

### Slide 1：任务与结果

- 输入：图片 224×224 + 文本 BPE 77 token；
- 输出：图像/文本各 512 维 L2 归一化向量；
- 两个方向：文字→图片、图片→文字；
- 结果：10/10 curated；图像/文本特征最大绝对误差 4.54×10⁻⁷ / 2.31×10⁻⁷；loss 1.29×10⁻⁵。

### Slide 2：CLIP 双塔

- 图上放双塔结构图；
- 说清“同一个 512 维空间、余弦相似度、对称对比损失”；
- 补一句“权重已微调，因此只做推理”。

### Slide 3：图像塔数据流

- 224×224 → 49 个 32×32 patch → 3072 维向量 → 768 维；
- 加 CLS 和位置编码；
- 12 层、12 头、每头 64；
- 取 CLS，LayerNorm，768→512，L2 归一化。

### Slide 4：patchify 和 attention

- 用 `[B,3,7,32,7,32] → [B,7,7,3,32,32] → [B,49,3072]` 讲轴变换；
- 用 `QK^T/√64` 讲缩放点积；
- 强调 `W.T`、稳定 softmax 和因果掩码。

### Slide 5：文本塔

- BPE 词表 49,408，77 token，SOT/EOT；
- 12 层因果 Transformer，512 维、8 头；
- 取首个 EOT，投影，L2；
- 说明“没有 padding mask，但因果掩码足以让 EOT 不看后面 PAD”。

### Slide 6：相似度与损失

- 写 `S = X_img X_txt^T`；
- 按列排序 vs 按行排序；
- 写两个方向的交叉熵；
- 说明减最大值，避免 `exp` 溢出。

### Slide 7：结果与演示

- 放检索示例图；
- 展示 `python test.py --check` 的 PASS；
- 展示 `python test.py --text "..."` 和 `--image "..."` 的两个命令输出；
- 说明 10/10 只是 curated 校验。

### Slide 8：工程细节与局限

- 纯 NumPy、无 PyTorch/open_clip；
- 权重 613 MB，未放 GitHub，需单独下载/Release/LFS；
- 20,000 条完整图库未包含，`--full-gallery` 需要恢复 `datasets/`；
- 可以做的优化：批处理、缓存、线程调优；
- 一句话总结：“我理解了张量形状、权重布局和数值稳定性，而不只是把空填上。”

---

## 12. 常见追问与简答

**Q1：为什么不用 PyTorch？**  
这是课程要求，目的是理解 Attention、Transformer 和 CLIP 的真实计算；NumPy 实现更有教学价值，也能验证自己是否真正看懂形状与权重布局。

**Q2：为什么图像塔和文本塔的头数、宽度不同？**  
这是 OpenCLIP ViT-B/32 的原结构：图像 768 宽、12 头，文本 512 宽、8 头，但每头都是 64 维。两者最后都投到 512 维共享空间。

**Q3：为什么图像权重要转置，`visual.proj` 不用？**  
因为 Linear/Conv 的权重在 checkpoint 中是 `[out,in]`，而 `visual.proj` 和 `text_projection` 存的是 `[in,out]`。以文件形状为准，不能凭习惯统一转置。

**Q4：为什么注意力要除以 `sqrt(64)`？**  
把点积的方差控制在合理范围，避免维度大时 softmax 数值饱和。

**Q5：为什么 softmax 要先减最大值？**  
数学上不变，数值上避免 `exp` 溢出。

**Q6：为什么文本塔没有 padding mask？**  
真实 OpenCLIP 文本塔只有因果掩码。PAD 在 EOT 后面，EOT 位置看不到后面的 PAD；而用于表示的正是 EOT。因此不需要额外的 padding-key mask。

**Q7：为什么取 EOT，不取 CLS？**  
这是 OpenCLIP 文本塔的设计：用每条文本最后一个有效 token（EOT）的表示做整段文本特征，再投影到共享空间。图像塔取 CLS 则是 ViT 的惯例。

**Q8：loss 为什么这么小？**  
权重是教师已经微调好的，模型对 10 对配对样例的正样本相似度约 0.74–0.81，明显高于负样本；再乘以约 100 的 logit scale，正确类别的 softmax 概率接近 1，所以交叉熵接近 0。这不是 bug。

**Q9：10/10 能说明模型准确率是 100% 吗？**  
不能。这是课程给定的 curated 样例，只能说明在这个小集合上检索结果和教师参考一致。真正评估要在 20,000 条完整图库上按 Recall@K 统计。

**Q10：为什么要 L2 归一化？**  
把点积变成余弦相似度，消除向量长度对相似度的影响；也方便温度缩放和 loss 的数值控制。

**Q11：为什么用 NumPy 推理比 PyTorch 慢？**  
NumPy 版本按图片/文本循环执行 12 层，缺少 PyTorch 的优化 kernel 和图级融合；但这个实现是正确性优先的教学实现。批处理、缓存和多线程能显著提高吞吐。

**Q12：项目里哪些是课程给的，哪些是你写的？**  
预处理、BPE、LayerNorm、GELU、权重加载、排序和测试是课程骨架提供的；我完成的是 9 个 TODO、45 个步骤，并补充了 README、实验结果、报告和图。

---

## 13. 关键公式小抄

- LayerNorm：

$$
\mathrm{LN}(x)=\gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
$$

- 注意力：

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

- 图像 L2 归一化：

$$
\hat{x}=\frac{x}{\max(\|x\|_2,10^{-12})}
$$

- 对比损失：

$$
\mathcal{L}=\frac{1}{2}(\mathcal{L}_{i\to t}+\mathcal{L}_{t\to i})
$$

- 每个方向的交叉熵（B 对）：

$$
\mathcal{L}_{i\to t}=-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(s S_{ii})}{\sum_{j=1}^{B}\exp(s S_{ij})}
$$

- 温度：$T\approx 1/100=0.01$，$s=e^{\text{logit\_scale}}$。
