# 零基础读代码：只会变量、if、for、函数也能看懂

> 这份材料写给这样的你：学过 Python 基础语法，但看到 `class`、`self`、`np`、`reshape`、`attention` 就发懵。
>
> 目标不是让你自己从零写模型，而是让你在老师指着代码提问时，能说出**这一行在干什么、为什么要写、不写会怎样**。
>
> 想看“把矩阵乘法、softmax、LayerNorm、attention 改写成 for 循环”的版本，直接读 [BASIC_TRANSLATION.md](BASIC_TRANSLATION.md)。

## 0. 先说清楚：为什么提交的代码不能改写成“纯基础语法”

课程给的代码骨架本身就是用**类 + NumPy 矩阵运算**写的，而且模型有 151M 个参数、12 层 Transformer、613 MB 权重。

- 如果把矩阵乘法、批处理全改成 `for` 一行行算，代码会慢到无法运行；
- 课程练习也要求保留 `ImageEncoder`、`MultiHeadAttention`、`TransformerBlock` 等结构和调用方式；
- 所以**提交代码保持课程框架**，另外给你一份“基础语法翻译版”和“老师问答卡”。

下面的内容只解释代码，不要求你会写同样复杂的代码。

---

## 1. 先看全景：程序到底在做什么

整个项目只有两条主线：

```text
图片路径
  → PreprocessImage（缩放、裁剪、减均值除标准差）
  → ImageEncoder（patch 切分 + 12 层 Transformer）
  → 512 个数字组成的图像向量

文本字符串
  → PreprocessText（清理 + BPE + SOT/EOT + 补齐到 77）
  → TextEncoder（12 层因果 Transformer + 取 EOT）
  → 512 个数字组成的文本向量

两个向量点积（对位相乘再相加）
  → 相似度分数
  → 排序
  → 文字找图：输出图片路径
  → 图片找文：输出 caption 和 headline
```

`test.py` 是入口。它先加载模型和 10 条示例图库，之后：

- 你输入文字，就走上面的“文本 → 图像”
- 你输入图片路径，就走上面的“图像 → 文本”

### 1.1 几个固定数字

| 名字 | 值 | 大白话 |
| --- | --- | --- |
| 图像输入 | `[B,3,224,224]` | B 张图，3 个颜色通道，高 224，宽 224 |
| patch | 32×32 | 把图切成小块，每块 32×32 像素 |
| image token | 50 | 49 个 patch + 1 个 CLS |
| text token | 77 | BPE 后的 ID，不够的补 0，最多 77 |
| 图像宽度 | 768 | 每张图有 50 个长度为 768 的数字序列 |
| 文本宽度 | 512 | 每条文本有 77 个长度为 512 的数字序列 |
| 最终向量 | 512 | 两个塔都输出长度 512 的数字列表 |
| 头数 | 图像 12，文本 8 | 把 768 拆成 12×64，把 512 拆成 8×64 |

这里的 `B` 是 batch size，也就是“一次同时处理几张图/几条文本”。默认图库有 10 条，所以检索时经常看到 `[10,512]`。

---

## 2. 代码里的 Python 语法：先认脸

你不需要会写下面全部语法，但老师指着代码时，你至少要能认出“这是类、这是字典、这是列表推导式”。

### 2.1 类、对象、`self`、`__init__`、`__call__`

项目里最常见的“高级语法”是类。可以把它理解成**模具**：

```python
class Dog:
    def __init__(self, name):
        self.name = name

    def bark(self):
        return self.name + " 在叫"
```

- `class Dog:`：定义一个“狗的模具”
- `def __init__(...):`：新建一个狗对象时自动执行，通常用来保存属性
- `self`：代表“当前这个对象自己”
- `self.name = name`：把名字保存到这个对象身上
- `def bark(self):`：狗对象的一个方法（函数）

创建对象和调用方法：

```python
d = Dog("小黑")
print(d.bark())      # 小黑 在叫
```

项目里同理：

```python
self.image_encoder = ImageEncoder(self.weights)
# 创建一个 ImageEncoder 对象，保存到 self.image_encoder
```

### 2.2 `__call__` 是什么

如果类里定义了 `__call__`，这个对象就可以像函数一样加括号调用：

```python
class Adder:
    def __call__(self, x):
        return x + 1

a = Adder()
print(a(3))          # 4
```

项目里：

```python
self.image_encoder(x)
```

实际会执行 `ImageEncoder.__call__(x)`。所以看到 `self.model.encode_image(...)`、`self.image_encoder(...)` 时，不用奇怪，它就是在调用对象里的函数。

### 2.3 字典、列表、元组、索引和切片

**字典**是“键 → 值”的查表：

```python
d = {"名字": "任惠庆", "学号": 2025681098}
print(d["名字"])
```

项目里：

```python
self.weights['visual.proj']
```

就是“打开 weights 这个字典，取出键 `visual.proj` 对应的权重数组”。

**列表**是有顺序的一组东西：

```python
a = [10, 20, 30]
print(a[0])     # 10
print(a[-1])    # 30
print(a[0:2])   # [10, 20]
```

**元组**和列表很像，但创建后不能改，例如 `(33, 127)`。代码里常用它表示“一对”数据，例如 BPE 的 `(a, b)`。

**索引/切片**：

```python
x[:, 0, :]      # 所有 batch，取第 0 个 token，保留全部特征
q[:, :, :W]     # 所有 batch、所有 token，取前 W 个特征
scores[:, :, i, i+1:]
```

`:` 的意思是“这个维度全都要”。三个维度 `[B,L,D]` 时，`x[:, 0, :]` 就是把 L 这个维度的第 0 项拿出来，结果变成 `[B,D]`。

### 2.4 列表推导式和生成器

最开始的写法可能是：

```python
result = []
for x in numbers:
    result.append(x * x)
```

列表推导式把它压缩成一行：

```python
result = [x * x for x in numbers]
```

项目里：

```python
[self.model.encode_image(...) for row in self.gallery]
```

就是“对图库每一条执行一次 encode_image，把结果收集成列表”。

带条件的写法：

```python
[x for x in numbers if x > 0]
```

就是“只收集大于 0 的 x”。

**生成器表达式**看起来像列表推导式，但用圆括号，计算得更省内存：

```python
sum(x * x for x in numbers)
```

和外层函数一起用时，经常充当“临时的一串数据”。不需要一开始就完全掌握，认出 `for ... in ...` 是“逐个产生”的意思即可。

### 2.5 `enumerate`、`zip`、`range`

```python
for i, value in enumerate(["a", "b"]):
    print(i, value)
```

结果：

```text
0 a
1 b
```

`enumerate` 同时给出下标和值。项目里用它来记录“第几个位置”。

```python
for name, score in zip(names, scores):
    print(name, score)
```

`zip` 把两个列表按位置配对。项目里用它把“值”和“字符码”组成字典。

`range(12)` 产生 0 到 11，常用于循环 12 层。

### 2.6 `with`：用完自动收尾

```python
with open("a.txt", "r") as f:
    content = f.read()
```

`with` 会在代码块结束时自动关闭文件，不需要手动 `close()`。项目里用它打开图片、JSON、npz 权重和 CSV。

### 2.7 `try / except`

```python
try:
    x = int("123")
except ValueError:
    x = 0
```

`try` 里出错就跳到 `except`，程序不会直接崩溃。项目里用它捕获“练习还没补完”的 `NotImplementedError`，以及下载失败时删除临时文件。

### 2.8 `lambda`

```python
def doubled(x):
    return x * 2

doubled = lambda x: x * 2
```

`lambda` 是没有名字的小函数。项目里：

```python
order.sort(key=lambda index: -float(scores[index]))
```

意思是“给每个候选下标一个排序依据：该下标的分数取负数”，这样原来的降序分数就变成升序排序。

### 2.9 `if __name__ == "__main__":`

```python
if __name__ == "__main__":
    main()
```

意思是：**只有直接运行这个文件时才执行 `main()`**；如果它只是被别的文件 import，就不自动运行。

项目里“运行 `python test.py`”会走到这里；如果其他文件只是导入 `CLIP`，就不会自动执行测试。

### 2.10 f-string

```python
name = "任惠庆"
print(f"你好，{name}")
```

`f"..."` 会把花括号里的变量替换成值。项目里用它输出进度、速度或文件路径。

---

## 3. NumPy 的 10 个动作（看懂 `np` 代码的关键）

### 3.1 数组和“形状”

```python
import numpy as np

a = np.array([1, 2, 3])       # 一维，shape=(3,)
b = np.array([[1, 2], [3, 4]]) # 二维，shape=(2,2)
print(a.shape)
```

项目里经常写 `x.shape = (B, L, D)`，意思是“B 个样本，每个样本有 L 个位置，每个位置有 D 个数字”。

### 3.2 `reshape`：换形状，不换数值

```python
x = np.arange(8)           # [0,1,2,3,4,5,6,7]
y = x.reshape(2, 4)
```

`y` 还是那 8 个数，只是排成 2 行 4 列。项目里用它把图片拆成 `[B,3,7,32,7,32]`。

### 3.3 `.T` 和 `transpose`：换轴顺序

```python
a = np.array([[1, 2, 3], [4, 5, 6]])
print(a.T)
```

会把 2 行 3 列变成 3 行 2 列。项目里的 `.T` 主要是把文本矩阵 `[M,512]` 变成 `[512,M]`，从而让矩阵乘法对齐。

### 3.4 `@` 和 `*` 不一样

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(a * b)     # [4,10,18]  对应位置相乘
```

`@` 是**矩阵乘法**：拿左边每一行和右边每一列做“对位相乘再相加”：

```python
print(np.array([[1, 2]]) @ np.array([[3], [4]]))   # [[11]]
```

为什么乘出来是 11？因为 `1×3 + 2×4 = 11`。项目里的 QK、图文相似度、线性层都在做这件事。

### 3.5 `axis=-1`：最后一个维度

```python
def softmax(numbers):
    row_max = numbers.max(axis=-1, keepdims=True)
    shifted = numbers - row_max
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)
```

`axis=-1` 就是“最后一个轴”。对 `[B,L,D]` 来说，`axis=-1` 是 D；对 `[B,H,L,L]` 来说，是最后一个 L。

### 3.6 `keepdims=True` 和“广播”

```python
a = np.array([[1, 2, 3], [4, 5, 6]])
row_mean = a.mean(axis=-1, keepdims=True)  # shape (2,1)
a - row_mean                               # (2,3) 和 (2,1) 自动对齐
```

`keepdims=True` 会保留一个大小为 1 的轴。这样 `[2,1]` 的均值才能和 `[2,3]` 的每行自动对齐，不用写循环。这就叫**广播**。

项目里 LayerNorm 的 `mean`、`variance` 就是这个写法。

### 3.7 `np.exp`、`np.sqrt`、`math.sqrt`

- `np.exp(x)`：对数组里每个元素算 e 的 x 次方；
- `np.sqrt(x)`：对数组里每个元素开根号；
- `math.sqrt(x)`：对一个普通数字开根号。

### 3.8 `np.tile`、`np.concatenate`、`np.stack`

```python
np.tile([1, 2], (3, 1))    # 把 [1,2] 重复 3 行
np.concatenate([a, b], axis=1)  # 在指定维度拼接
np.stack([x, y])             # 把几个同样形状的数组摞起来
```

项目里：

- `np.tile(self.cls, ...)`：为每张图复制一份 CLS；
- `np.concatenate([cls, patches], axis=1)`：把 CLS 接到 patch 前面；
- `np.stack([...])`：从每条样本里取出 EOT 向量，摞成 `[B,512]`。

### 3.9 布尔索引

```python
lengths[lengths < 1e-12] = 1e-12
```

意思是“找出 lengths 里小于 1e-12 的元素，把它们改成 1e-12”。项目里用它在归一化前防止除以 0。

### 3.10 `with np.load(...) as data`

`np.load` 打开的是 `.npz` 压缩包；`with` 结束后会自动关闭。`data.files` 是里面所有数组的名字。

---

## 4. 每个文件的大白话版本

每个文件更细的逐行注释在 [annotated/README.md](../annotated/README.md)。

### 4.1 `preprocess_image.py`

**一句话：把图片变成模型可以吃进去的数字。**

- 找到短边，等比缩放到 224；
- 再在长边上居中裁 224×224；
- 像素除以 255；
- 按通道减均值、除标准差；
- 从 `[H,W,C]` 变成 `[1,3,224,224]`。

老师若问“为什么要减均值除标准差”：为了让输入分布接近模型训练时看过的情况，否则数值尺度不一致。

### 4.2 `image_encoder.py`

**一句话：把图片切成 patch，经过 12 层神经网络，得到 512 维向量。**

按代码执行顺序：

1. `patchify`：`[B,3,224,224]` → `[B,49,3072]`
2. `patches @ patch_weight.T`：每个 patch 从 3072 维变成 768 维
3. 拼上 CLS 和位置编码：`[B,50,768]`
4. 12 个 `TransformerBlock`：每层做“注意力 + MLP”，两者都带残差
5. 取第 0 个 CLS：`[B,768]`
6. `post_norm` + `projection`：`[B,512]`
7. L2 归一化：每行长度变成 1

里面最容易晕的几个类：

| 类 | 大白话 |
| --- | --- |
| `LayerNorm` | 把每个 token 的数字标准化，让数值更稳定 |
| `MultiHeadAttention` | 让每个 token 去看其他 token，按相关性取信息 |
| `GELU` | 一个非线性激活函数，公式是 `0.5*x*(1+erf(x/√2))` |
| `TransformerBlock` | 注意力 + MLP 的组合，每部分前后有残差 |
| `ImageEncoder` | 整座图像塔 |

### 4.3 `preprocess_text.py`

**一句话：把字符串变成固定 77 个 token ID。**

流程是：

1. `clean`：解 HTML、统一引号、连字、全角字符、转小写
2. `tokenize`：把文本粗切成“字母块、数字、标点、缩写”
3. 把每个字符转成 UTF-8 字节，再用 `byte_encoder` 映射成可打印字符
4. `bpe`：按合并规则不断把相邻两个 token 合成一个
5. 查 `vocab` 得到整数 ID
6. 前后加 SOT=49406、EOT=49407
7. 截断到 77；不够的补 0；最后一个位置强制 EOT

为什么用 BPE：如果每个字符一个 token，序列太长；如果每个词一个 token，词表太大。BPE 在中间取平衡。

### 4.4 `text_encoder.py`

**一句话：输入 77 个 token ID，输出 512 维文本向量。**

1. `embedding[tokens]`：把每个 ID 查表成 512 维向量
2. 加位置编码：`[B,77,512]`
3. 12 层 Transformer，`causal=True`
4. 找到每条文本的 EOT 位置
5. 把 EOT 向量叠成 `[B,512]`
6. 乘 `text_projection`，再做 L2 归一化

### 4.5 `clip.py`

**一句话：把两个塔接起来，算相似度和对比损失。**

- `CLIP.__init__`：读权重，创建两个预处理器和两个塔
- `encode_image` 和 `encode_text`：单条编码接口
- `similarity`：`images [N,512] @ texts.T [512,M]` → `[N,M]`
- `contrastive_loss`：对每一行、每一列算交叉熵，再平均
- `rank`：把分数从大到小排序

### 4.6 `test.py`

**一句话：整个项目的“前台服务员”。**

- `Test.__init__`：加载模型、图库、10 个检索案例
- `text_to_image`：文字 → 图库打分 → 输出图片
- `image_to_text`：图片 → 文本库打分 → 输出 caption/headline
- `results`：把分数整理成带文章信息的字典
- `run`：`--check` 的数值验证和 10 个案例
- `main`：解析命令行参数，决定是交互、检查还是查询

### 4.7 `download_weights.py`

**一句话：下载 613 MB 权重，并校验有没有下坏。**

- 先看本地有没有 `openclip.npz`
- 有就直接校验大小和 SHA-256
- 没有就分块下载到 `.part`
- 校验通过再改名为正式文件
- 失败就删除临时文件

---

## 5. 老师指着代码时，脑子里先做这 4 件事

1. **看函数名**：这个函数整体是干什么的？
2. **看输入输出形状**：`[B,L,D]`？`[B,512]`？
3. **看这一行的动作**：查表、矩阵乘法、归一化、排序、取某个 token……
4. **想删掉它会发生什么**：形状对不上？少了一个步骤？数值变了？

可以套用这句话回答：

> “这段代码的目标是____；它的输入是____，输出是____；这一行的作用是____；如果删掉会____；如果轴/参数改错会____。”

---

## 6. 建议的复习顺序（约 1 小时）

1. **15 分钟**：读本文件第 1～3 节，知道 `@`、`.T`、`axis`、`keepdims`、广播。
2. **20 分钟**：读本文件第 4 节，按“一句话流程”复述 7 个文件。
3. **20 分钟**：读 [TEACHER_QA.md](TEACHER_QA.md)，把 10 个关键代码行的“三连问”读熟。
4. **5 分钟**：不看答案，自己用大白话复述一次 `image_encoder.py` 和 `clip.py`。

如果只剩 10 分钟，只看：

- 图像塔：切 patch → 投影 768 → 12 层 → CLS → 512 → L2
- 文本塔：BPE → 77×512 → 12 层 causal → EOT → 512 → L2
- 相似度：`images @ texts.T`，按列/按行排序
- attention：`Q@Kᵀ/√64` → softmax → `@V`
- 损失：每个方向的行交叉熵，减最大值，取对角线

对应的“老师会问什么”，见 [TEACHER_QA.md](TEACHER_QA.md)。
