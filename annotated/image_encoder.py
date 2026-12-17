# ============================================================================
# 【逐行注释版】image_encoder.py
# 作用：实现图像塔（ViT-B/32）会用到的 LayerNorm、多头注意力、TransformerBlock
#       和 ImageEncoder，把 [B,3,224,224] 图片编码成 [B,512] 单位向量。
# 说明：代码逻辑与仓库根目录同名文件一致，只增加了中文逐行注释。
# 本文件对应课程练习 TODO-01 至 TODO-06。
# ============================================================================

import math  # math.sqrt 用于注意力缩放；math.erf 用于精确 GELU
import numpy as np  # 所有数组、矩阵乘法和广播都由 NumPy 完成


class LayerNorm:  # LayerNorm：对每个 token 的最后一维特征做归一化
    def __init__(self, weight, bias):  # 保存从权重文件读到的缩放 γ 和偏移 β
        self.weight = weight  # 形状 [D]；D=768（图像）或 512（文本）
        self.bias = bias  # 形状 [D]；与 weight 一一对应

    def __call__(self, x):  # ln(x)；支持 [B,L,D]，也支持单独取 CLS 后的 [B,D]
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        mean = x.mean(axis=-1, keepdims=True)  # 沿特征维求均值，保留轴：[B,L,1]
        centered = x - mean  # 每个特征减去自己的均值：[B,L,D]
        variance = (centered * centered).mean(axis=-1, keepdims=True)  # 平方后再平均，得到方差
        normalized = centered / np.sqrt(variance + 1e-5)  # 除以标准差；加 1e-5 防止除零
        return normalized * self.weight + self.bias  # 乘可学习的 γ，再加 β；广播到 [B,L,D]


class MultiHeadAttention:  # 多头自注意力：Q、K、V 都来自同一个输入 x
    def __init__(self, weights, prefix, heads):  # 从权重字典里取出这一层的注意力权重
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]：Q/K/V 合并的一次性投影矩阵
        self.qkv_bias = weights[prefix + '.in_proj_bias']  # [3D]：Q/K/V 的合并偏置
        self.out_weight = weights[prefix + '.out_proj.weight']  # [D,D]：输出投影
        self.out_bias = weights[prefix + '.out_proj.bias']  # [D]：输出偏置
        self.heads = heads  # 头数 H：图像塔 12，文本塔 8
        self.width = self.out_bias.shape[0]  # 特征宽度 D：由偏置长度得到
        self.head_dim = self.width // heads  # 每头维度：768/12=64，512/8=64

    def split_heads(self, x):  # 把一个 [B,L,D] 张量拆成 H 个 [B,H,L,64]
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        batch, tokens, features = x.shape  # 解包：B、序列长度 L、特征宽度 D
        split = x.reshape(batch, tokens, self.heads, self.head_dim)
        # 把最后的 D 轴拆成 H × 64；此时形状是 [B,L,H,64]，但头轴在 L 后面
        return split.transpose(0, 2, 1, 3)
        # 把 H 移到 L 前面：[B,L,H,64] → [B,H,L,64]；后面的矩阵乘法就能按头批量计算

    def __call__(self, x, causal=False):  # 计算多头注意力；输入/输出都是 [B,L,D]
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        # 一次性完成 QKV 投影：[B,L,D] @ [D,3D] → [B,L,3D]。
        # qkv_weight 原布局是 [out=3D,in=D]，所以这里必须转置成 [D,3D]。
        q = qkv[:, :, :self.width]  # 从 [B,L,3D] 取前 D 个特征作为 Q
        k = qkv[:, :, self.width:2 * self.width]  # 取中间 D 个特征作为 K
        v = qkv[:, :, 2 * self.width:]  # 取最后 D 个特征作为 V
        q = self.split_heads(q)  # Q：[B,L,D] → [B,H,L,64]
        k = self.split_heads(k)  # K：[B,L,D] → [B,H,L,64]
        v = self.split_heads(v)  # V：[B,L,D] → [B,H,L,64]
        k = k.transpose(0, 1, 3, 2)  # 把 K 的最后两轴转置：[B,H,L,64] → [B,H,64,L]
        scores = (q @ k) / math.sqrt(self.head_dim)
        # Q @ Kᵀ：[B,H,L,64] @ [B,H,64,L] → [B,H,L,L]。
        # 除以 √64=8，是缩放点积注意力，防止分数随维度变大导致 softmax 过尖。
        # 本 checkpoint 的文本塔没有 padding-key mask，只有因果 mask。
        if causal:  # 只有文本塔把它设为 True；图像塔传 False
            for query in range(x.shape[1]):  # 遍历每个 query 位置（行）
                scores[:, :, query, query + 1:] = -1e9
                # 把当前 query 之后的所有 key（未来位置）设为极小值。
                # softmax 后这些位置的权重约为 0，所以位置 i 只能看到 0..i。
        row_max = scores.max(axis=-1, keepdims=True)  # 每行（每个 query 对全部 key）的最大分数：[B,H,L,1]
        shifted = scores - row_max  # 减去最大值，保证接下来 exp 的值 ≤ 0，提升数值稳定性
        weights = np.exp(shifted)  # 逐元素取指数：[B,H,L,L]
        weights = weights / weights.sum(axis=-1, keepdims=True)  # 每行除以总和，得到注意力概率
        context = weights @ v  # 用注意力概率对 V 加权求和：[B,H,L,64]
        context = context.transpose(0, 2, 1, 3)  # 头维移回去：[B,H,L,64] → [B,L,H,64]
        context = context.reshape(x.shape)  # 把头接回特征维：[B,L,H,64] → [B,L,D]
        return context @ self.out_weight.T + self.out_bias
        # 最后对拼接后的特征做输出投影：[B,L,D] @ [D,D] → [B,L,D]


class GELU:  # GELU 激活：OpenCLIP checkpoint 使用的是 erf 版，不是 tanh 近似
    def __call__(self, x):  # 逐元素激活，不改变形状
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        values = x.reshape(-1)  # 展平成一维，方便用 Python for 循环访问每个标量
        activated = []  # 用来收集每个标量的 erf 结果
        divisor = math.sqrt(2.0)  # erf 的参数是 x/√2
        for value in values:  # 逐个元素处理（课程限定用基础循环，不调用高级激活库）
            activated.append(math.erf(float(value) / divisor))  # 计算 erf(x/√2) 并保存
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)
        # 转回 float32，再恢复成输入张量的形状；后续可以和 x 逐元素运算
        return 0.5 * x * (1.0 + erf_values)  # GELU(x) = 0.5*x*(1+erf(x/√2))


class TransformerBlock:  # 一个 Transformer block：Pre-LN + 注意力 + 残差，再 Pre-LN + MLP + 残差
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        # 第一个 LayerNorm：在注意力之前做归一化；图像用 768 维，文本用 512 维
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        # 第二个 LayerNorm：在 MLP 之前做归一化
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)  # 本层的多头注意力
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]：MLP 第一层
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']  # [4D]
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]：MLP 第二层
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']  # [D]
        self.gelu = GELU()  # 复用同一个 GELU 实现（它没有可学习参数）

    def __call__(self, x, causal=False):  # 输入输出都是 [B,L,D]
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        normalized = self.norm1(x)  # 先 LayerNorm，再把结果送去注意力
        attended = self.attention(normalized, causal=causal)  # 计算注意力；causal 由文本/图像塔传入
        x = x + attended  # 第一个残差：保留原输入 x，再加上注意力输出
        normalized = self.norm2(x)  # 在残差后的 x 上再做一次 LayerNorm
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias  # MLP 第一层：[B,L,D] → [B,L,4D]
        hidden = self.gelu(hidden)  # 非线性激活，形状不变
        output = hidden @ self.fc2_weight.T + self.fc2_bias  # MLP 第二层：[B,L,4D] → [B,L,D]
        return x + output  # 第二个残差：原 x 加 MLP 输出


class ImageEncoder:  # 图像塔：ViT-B/32 的 patch 化、12 层 Transformer、CLS 池化和投影
    def __init__(self, weights):  # 从权重字典中装好图像塔需要的全部参数
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)  # [768,3,32,32] → [768,3072]
        # 原卷积核按输出通道×输入通道×高×宽存储；把它展平成 [768,3072] 就等价于 patch 线性层
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)  # CLS token：[1,1,768]
        self.position = weights['visual.positional_embedding']  # [50,768]：49 个 patch + 1 个 CLS 的位置编码
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        # Transformer 之前的 LayerNorm
        self.blocks = []  # 保存 12 个 TransformerBlock
        for layer in range(12):  # 图像塔共 12 层
            prefix = 'visual.transformer.resblocks.' + str(layer)  # 第 layer 层的权重前缀
            self.blocks.append(TransformerBlock(weights, prefix, 12))  # 图像塔每层 12 头
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        # 取 CLS 之后的 LayerNorm
        self.projection = weights['visual.proj']  # [768,512]：视觉特征 → 共享 512 维空间

    def patchify(self, images):  # 把图片切成 49 个 patch，每个 patch 展平成 3072 维
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
        batch = images.shape[0]  # 取出批大小 B
        patches = images.reshape(batch, 3, 7, 32, 7, 32)  # [B,3,224,224] → [B,3,7,32,7,32]
        # 224=7×32：现在每个轴分别是 通道、patch 行、行内像素、patch 列、列内像素
        patches = patches.transpose(0, 2, 4, 1, 3, 5)  # → [B,7,7,3,32,32]
        # 把 patch 的行/列（7,7）移到通道和像素前面，方便最后按 patch 展平
        return patches.reshape(batch, 49, 3 * 32 * 32)  # 7×7=49，3×32×32=3072

    def embed(self, images):  # 生成视觉 token：[B,50,768]
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        patches = self.patchify(images)  # [B,3,224,224] → [B,49,3072]
        patches = patches @ self.patch_weight.T  # 每个 patch 线性投影：[B,49,3072] → [B,49,768]
        cls = np.tile(self.cls, (images.shape[0], 1, 1))  # 把 [1,1,768] 的 CLS 复制到每张图
        tokens = np.concatenate([cls, patches], axis=1)  # 在序列维拼接：[B,50,768]，CLS 在第 0 位
        return tokens + self.position  # 加上 [50,768] 的学习位置编码，广播到 batch

    def __call__(self, images):  # 图像塔完整前向：返回 [B,512] 单位向量
        """TODO-06: Return unit-length image vectors; [B,512]."""
        x = self.embed(images)  # [B,3,224,224] → [B,50,768]
        x = self.pre_norm(x)  # Transformer 前对所有 token 做 LayerNorm
        for block in self.blocks:  # 依次过 12 层
            x = block(x, causal=False)  # 图像 token 之间全部互相可见，不做因果遮挡
        x = x[:, 0, :]  # 取第 0 个 token（CLS）作为整张图的表示：[B,50,768] → [B,768]
        x = self.post_norm(x) @ self.projection  # LayerNorm + 768→512 投影：[B,512]
        # 注意：visual.proj 的布局已经是 [in=768, out=512]，所以这里不转置
        lengths = np.sqrt((x * x).sum(axis=-1, keepdims=True))  # 每行 L2 长度；[B,1]
        lengths[lengths < 1e-12] = 1e-12  # 防止除零：把过小的长度钳制到 1e-12
        return x / lengths  # 按行归一化：[B,512]，最后点积就等价于余弦相似度
