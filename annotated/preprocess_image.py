# ============================================================================
# 【逐行注释版】preprocess_image.py
# 作用：把任意一张图片变成 OpenCLIP ViT-B/32 需要的 [1, 3, 224, 224] 张量。
# 说明：这是独立的学习副本，代码逻辑与仓库根目录同名文件一致，只增加了中文注释。
# ============================================================================

import numpy as np  # 导入 NumPy，用数组做像素归一化、转置和广播
from PIL import Image  # 导入 Pillow 的 Image 类，用来打开、缩放和裁剪图片


class PreprocessImage:  # 图片预处理器：把外部图片包装成模型输入
    def __call__(self, path):  # 让对象可以像函数一样调用：preprocess(path)
        """Provided: OpenCLIP shortest-edge bicubic resize and center crop."""
        with Image.open(path) as image:  # 打开图片；with 确保文件用完会自动关闭
            width, height = image.size  # 读取原图宽高（单位是像素）
            if width <= height:  # 如果是竖图或正方形图，宽是短边
                size = (224, int(224 * height / width))  # 宽缩到 224，高按比例放大/缩小
            else:  # 否则高是短边
                size = (int(224 * width / height), 224)  # 高缩到 224，宽按比例变化
            image = image.resize(size, Image.Resampling.BICUBIC)  # 用双三次插值缩放到目标尺寸
            left = round((size[0] - 224) / 2)  # 计算中心裁剪的左边界
            top = round((size[1] - 224) / 2)  # 计算中心裁剪的上边界
            image = image.crop((left, top, left + 224, top + 224)).convert('RGB')
            # 上面这行：以中心为准裁出 224×224，再统一转成三通道 RGB（灰度图也会变成 3 通道）
            return self.to_tensor(image)  # 裁剪后的 PIL 图片转成归一化 NumPy 张量

    def to_tensor(self, image):  # 把 224×224 的 RGB 图片转成模型需要的浮点数组
        """Provided: Convert the cropped PIL image to an OpenCLIP input array.
        Input: RGB PIL image of size (224,224). Output: float32 [1,3,224,224].
        Step 1: np.array(image,dtype=np.float32) gives [224,224,3]. Divide by 255.
        Step 2: Transpose axes (2,0,1), producing CHW [3,224,224].
        Step 3: Create float32 mean=[0.48145466,0.4578275,0.40821073] and
        std=[0.26862954,0.26130258,0.27577711], each reshaped to [3,1,1].
        Step 4: Compute (pixels-mean)/std channel by channel using broadcasting.
        Step 5: Add a leading batch axis; return the normalized batch array.
        These constants and the provided resize/crop must match both checkpoints.
        """
        pixels = np.array(image, dtype='float32').transpose(2, 0, 1) / np.float32(255)
        # 上面这行分三步：
        # 1) PIL 图片转成 [H,W,C]=[224,224,3] 的 float32 数组；
        # 2) transpose(2,0,1) 把轴改成 [C,H,W]=[3,224,224]（PyTorch/OpenCLIP 的通道优先布局）；
        # 3) 除以 255，把 0–255 的像素值映射到 0–1。
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
        # OpenCLIP 在 ImageNet 上统计的三通道均值；[3,1,1] 是为了让 mean 能与 [3,224,224] 广播。
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
        # 三通道标准差；同样整理成 [3,1,1]，按通道分别做标准化。
        return ((pixels - mean) / std)[None]
        # 先按通道做标准化，再用 [None] 在最前面加 batch 维，最终形状是 [1,3,224,224]。
