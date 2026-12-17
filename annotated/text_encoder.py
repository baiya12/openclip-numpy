# ============================================================================
# 【逐行注释版】text_encoder.py
# 作用：实现文本塔。文本 token → 词嵌入+位置编码 → 12 层因果 Transformer
#       → 取首个 EOT → 投影到 512 维 → L2 归一化。
# 说明：代码逻辑与仓库根目录同名文件一致，只增加了中文逐行注释。
# 本文件对应课程练习 TODO-07。
# ============================================================================

import numpy as np  # NumPy：查表、堆叠、矩阵乘法和 L2 归一化
from image_encoder import LayerNorm, TransformerBlock
# 文本塔复用图像塔文件里已经写好的 LayerNorm 和 TransformerBlock，避免重复实现


class TextEncoder:  # 文本塔：把 [B,77] 的 token ID 编码成 [B,512] 单位向量
    def __init__(self, weights):  # 从权重字典加载文本塔参数
        self.embedding = weights['token_embedding.weight']  # [49408,512]：每个 BPE token ID 对应一行 512 维向量
        self.position = weights['positional_embedding']  # [77,512]：每个位置的 512 维位置向量
        self.blocks = []  # 保存 12 个 TransformerBlock
        for layer in range(12):  # 文本塔也是 12 层
            prefix = 'transformer.resblocks.' + str(layer)  # 第 layer 层的参数名前缀
            self.blocks.append(TransformerBlock(weights, prefix, 8))  # 文本塔每层 8 头
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        # 全部 Transformer 层之后的 LayerNorm
        self.projection = weights['text_projection']  # [512,512]：文本表示投影到共享空间

    def embed(self, tokens):  # 把 token ID 变成向量，并加上位置编码
        """Provided: Look up word vectors and add the learned positions."""
        words = self.embedding[tokens]  # 高级索引：按 token ID 取对应行；[B,77] → [B,77,512]
        return words + self.position  # 加位置向量；[77,512] 广播到 batch 维

    def __call__(self, tokens):  # 文本塔完整前向：返回 [B,512] 单位向量
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        x = self.embed(tokens)  # [B,77] → [B,77,512]
        for block in self.blocks:  # 依次过 12 层
            x = block(x, causal=True)  # 文本必须使用因果掩码，防止位置 i 看到 i 之后的 token
        x = self.post_norm(x)  # 对全部 77 个输出 token 做 LayerNorm：[B,77,512]
        eot = []  # 用来保存每条样本里首个 EOT 的位置
        for row in tokens:  # 逐条样本扫描 token ID
            for index, token in enumerate(row):  # 从左到右找第一个 EOT
                if token == 49407:  # EOT=49407 是 OpenCLIP 的结束 token
                    eot.append(index)  # 记录这条样本的 EOT 下标
                    break  # 找到首个就停止；用户文本本身带的 EOT 也不会影响“第一个”
        pooled = np.stack([x[index, position] for index, position in enumerate(eot)])
        # 逐条取出 x[b, eot[b], :]；每个是 [512]，stack 成 [B,512]
        output = pooled @ self.projection  # 投影到共享空间：[B,512] @ [512,512] → [B,512]
        # text_projection 的布局是 [in,out]，所以直接乘；它是 512×512 方阵，误转置后形状也不会报错
        squared = output * output  # 逐元素平方
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))  # 每行 L2 长度：[B,1]
        lengths[lengths < 1e-12] = 1e-12  # 防除零：长度太小就钳制到 1e-12
        return output / lengths  # 按行归一化，最终得到单位向量：[B,512]
