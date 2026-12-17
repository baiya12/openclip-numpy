# ============================================================================
# 【逐行注释版】clip.py
# 作用：加载模型权重，连接图像塔与文本塔，计算余弦相似度矩阵、对称 CLIP loss，
#       并提供排序函数。检索入口 test.py 会调用这个文件。
# 说明：代码逻辑与仓库根目录同名文件一致，只增加了中文逐行注释。
# 本文件对应课程练习 TODO-08 和 TODO-09。
# ============================================================================

import json  # 读取 npz 中的 metadata（JSON 字符串）
import math  # 损失函数里用 math.log 计算标量的对数和
from pathlib import Path  # 处理跨平台的文件路径
import numpy as np  # 权重加载、矩阵乘法和排序
from preprocess_image import PreprocessImage  # 图像的缩放/裁剪/归一化
from preprocess_text import PreprocessText  # 文本的 BPE、截断与 padding
from image_encoder import ImageEncoder  # 图像 Transformer 塔
from text_encoder import TextEncoder  # 文本 Transformer 塔


class CLIP:  # 整个模型：权重 + 两个塔 + 相似度 + 损失 + 排序
    def __init__(self, path=None):  # 创建模型；默认加载同目录下的 openclip.npz
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:  # 没有显式传路径时……
            path = Path(__file__).resolve().parent / 'openclip.npz'  # 默认路径 = 本文件所在目录/openclip.npz
        self.weights = {}  # 先建一个字典，后面存所有模型参数
        with np.load(path, allow_pickle=False) as data:  # 打开 npz；关闭 pickle 提高加载安全性
            self.metadata = json.loads(str(data['metadata']))  # 元信息（模型结构、来源、校验值等）
            merges = data['bpe_merges'].tolist()  # 取出 BPE 合并规则，转成 Python 列表
            for key in data.files:  # 遍历 npz 中每个数组名
                if key not in ('metadata', 'format_version', 'bpe_merges'):  # 跳过三个非权重项
                    self.weights[key] = data[key]  # 其余张量都存到 self.weights 字典
        self.preprocess_image = PreprocessImage()  # 图像预处理器实例
        self.preprocess_text = PreprocessText(merges)  # 文本预处理器实例；需要 BPE merges
        self.image_encoder = ImageEncoder(self.weights)  # 图像塔；从 self.weights 取所需参数
        self.text_encoder = TextEncoder(self.weights)  # 文本塔；从 self.weights 取所需参数

    def encode_image(self, path):  # 对外接口：图片路径 → [1,512] 单位向量
        return self.image_encoder(self.preprocess_image(path))
        # 先做 Pillow 预处理得到 [1,3,224,224]，再送入 ImageEncoder；返回 [1,512]

    def encode_text(self, text):  # 对外接口：字符串（或字符串列表）→ [B,512] 单位向量
        return self.text_encoder(self.preprocess_text(text))
        # 先做 BPE 和 padding 得到 [B,77]，再送入 TextEncoder；返回 [B,512]

    def similarity(self, images, texts):  # 计算所有图片与所有文本的余弦相似度矩阵
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        transposed = texts.T  # [M,512] → [512,M]，为矩阵乘法准备右矩阵
        return images @ transposed  # [N,512] @ [512,M] → [N,M] 的分数矩阵
        # 两个塔的输出都是单位向量，所以点积就是余弦相似度

    def contrastive_loss(self, images, texts):  # 对称 CLIP 交叉熵损失
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        scores = self.similarity(images, texts)  # [B,B]；对角线是 B 个正确配对
        scale = np.exp(self.weights['logit_scale'])  # 学习到的逆温度 s；本模型约 exp(4.605)≈100
        logits = scores * scale  # 温度缩放：[B,B]；温度 T=1/s≈0.01
        losses = []  # 保存两个方向的平均损失
        for direction in (logits, logits.T):  # 先看行方向（图→文），再看列方向（文→图）
            row_max = direction.max(axis=1, keepdims=True)  # 每行最大值；减掉它可防 exp 溢出
            shifted = direction - row_max  # 平移后的分数；每行最大值变为 0
            sums = np.exp(shifted).sum(axis=1)  # 每行的 exp 之和；形状 [B]
            row_losses = [math.log(float(total)) - float(shifted[index, index])
                          for index, total in enumerate(sums)]
            # 上面这行：第 i 行的交叉熵 = log(候选指数和) - 正确类别的平移后 logit。
            # 因为正确配对都在对角线上，正确 logit 就是 shifted[i,i]；不需要 one-hot。
            losses.append(sum(row_losses) / len(row_losses))  # 当前方向 B 个样本的平均损失
        return float(sum(losses) / len(losses))  # 两个方向再取平均，返回 Python 标量

    def rank(self, scores):  # 对一组候选分数从大到小排序，返回索引
        """Provided: Rank candidates using Python's stable basic list sorting."""
        order = list(range(len(scores)))  # 生成 [0,1,…,N-1] 的候选下标
        order.sort(key=lambda index: -float(scores[index]))  # 按分数的相反数升序排 = 按分数降序排
        return np.array(order, dtype='int64')  # 转成 int64 NumPy 数组，便于切片和索引
