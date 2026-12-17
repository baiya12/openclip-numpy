# 把核心代码翻译成“纯基础语法”

> 这里只为了帮助你理解，不是项目的正式代码。
>
> 项目正式代码必须使用 NumPy 的批量矩阵运算；下面这些 `for` 循环版本会慢很多。它们省略了 batch、多个 head、causal mask 等细节，但数学含义是一样的。

## 1. 矩阵乘法 `@`：其实就是“行和列对位相乘再相加”

项目里：

```python
scores = q @ k
```

假设 `q` 有 2 行 3 列，`k` 有 3 行 2 列，那么 `q @ k` 的结果是一个 2 行 2 列的矩阵。

用基础语法写：

```python
def matmul_basic(a, b):
    rows = len(a)
    cols = len(b[0])
    inner = len(b)
    result = [[0.0] * cols for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            total = 0.0
            for t in range(inner):
                total = total + a[i][t] * b[t][j]
            result[i][j] = total

    return result
```

用到的只有：

- `len` 取长度；
- 双层/三层 `for`；
- 列表下标 `a[i][t]`；
- 累加。

项目里的 `q @ k` 就是把这个过程交给 NumPy，在底层一次算完很多批次和很多头。

## 2. softmax：把一行数变成“总和为 1 的概率”

项目里：

```python
row_max = scores.max(axis=-1, keepdims=True)
shifted = scores - row_max
weights = np.exp(shifted)
weights = weights / weights.sum(axis=-1, keepdims=True)
```

用基础语法写一行的版本：

```python
import math

def softmax_basic(numbers):
    biggest = max(numbers)

    exps = []
    for x in numbers:
        exps.append(math.exp(x - biggest))

    total = sum(exps)
    probabilities = []
    for x in exps:
        probabilities.append(x / total)

    return probabilities
```

为什么先减 `biggest`：

- 数学上：`exp(x - biggest) / sum(exp(x - biggest))` 和原式完全一样；
- 数值上：防止 `exp` 的参数太大，float 放不下。

项目里一次处理一整行分数，所以用 `np.exp` 和 `sum(axis=-1)`；`axis=-1` 就是“对每一行分别求”。

## 3. LayerNorm：先减均值、再除标准差、最后乘 γ 加 β

项目里：

```python
mean = x.mean(axis=-1, keepdims=True)
centered = x - mean
variance = (centered * centered).mean(axis=-1, keepdims=True)
normalized = centered / np.sqrt(variance + 1e-5)
return normalized * self.weight + self.bias
```

针对一个向量的基础语法版本：

```python
import math

def layer_norm_basic(values, gamma, beta):
    mean = sum(values) / len(values)

    centered = []
    for x in values:
        centered.append(x - mean)

    square_sum = 0.0
    for x in centered:
        square_sum = square_sum + x * x
    variance = square_sum / len(values)

    normalized = []
    for x in centered:
        normalized.append(x / math.sqrt(variance + 1e-5))

    result = []
    for i in range(len(values)):
        result.append(normalized[i] * gamma[i] + beta[i])

    return result
```

对应关系：

- `values`：一个 token 的特征向量；
- `gamma`、`beta`：模型学到的缩放和偏移；
- `variance` 里除以 `len(values)`：这是代码用的“有偏方差”；
- `+ 1e-5`：防止除 0。

## 4. 单头注意力：Q、K、V 的循环版

这里只演示一个 head、没有 mask 的核心思想：

```python
import math

def attention_basic(q, k, v):
    length = len(q)
    dim = len(q[0])

    # 第一步：每个 query 和每个 key 做点积，再除以 sqrt(dim)
    scores = []
    for i in range(length):
        row = []
        for j in range(length):
            dot = 0.0
            for d in range(dim):
                dot = dot + q[i][d] * k[j][d]
            row.append(dot / math.sqrt(dim))
        scores.append(row)

    # 第二步：对每一行做 softmax
    weights = []
    for row in scores:
        weights.append(softmax_basic(row))

    # 第三步：用概率对 V 加权求和
    output = []
    for i in range(length):
        out_row = [0.0] * dim
        for j in range(length):
            for d in range(dim):
                out_row[d] = out_row[d] + weights[i][j] * v[j][d]
        output.append(out_row)

    return output
```

对应到项目代码：

```python
scores = (q @ k) / math.sqrt(self.head_dim)
weights = np.exp(shifted)
weights = weights / weights.sum(axis=-1, keepdims=True)
context = weights @ v
```

只用基础语法能看懂三件事：

1. **Q 和 K 做点积**：问“query i 和 key j 有多配”；
2. **softmax**：把一行分数变成和为 1 的权重；
3. **权重乘 V**：按权重把多个 value 向量混合成一个输出向量。

项目正式代码在此基础上多了：

- batch 维 `B`；
- 多头 `H`（图像 12 头、文本 8 头）；
- 文本塔的因果 mask；
- 最后的输出线性投影；
- 每头维度固定 64，所以 `math.sqrt(self.head_dim) = 8`。

## 5. 为什么正式代码不写成这些循环

如果图片塔每层有 50 个 token、12 个头、12 层，再加上 10 张图和 512/768 维特征，三重/四重循环会非常慢。

NumPy 的 `@` 一次就能对很多批次、很多头同时做矩阵乘法，速度来自底层 C 实现。因此：

- **理解**：可以用上面的基础循环版本；
- **运行**：必须使用项目里的 NumPy 向量化版本。

这也是老师可能会问的点：如果问“为什么不用 for 循环”，可以回答“为了速度，而且 NumPy 的矩阵运算表达更简洁”；如果问“循环版和矩阵运算版有什么关系”，可以回答“它们做的是同一件事，只是 `@` 把多层循环一次性算完了”。
