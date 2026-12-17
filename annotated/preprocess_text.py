# ============================================================================
# 【逐行注释版】preprocess_text.py
# 作用：实现 CLIP 文本端真正使用的字节级 BPE：文本清理 → Unicode 粗分词 →
#       BPE 合并 → token ID → SOT/EOT → 77 长度截断/补 PAD。
# 说明：代码逻辑与仓库根目录同名文件一致，只增加了中文逐行注释。
# ============================================================================

import html  # html.unescape 还原 HTML 实体
import unicodedata  # 获取 Unicode 类别、做 NFKC/NFC 归一化
import numpy as np  # 只在最后构造和返回 token ID 矩阵


class PreprocessText:  # 文本预处理器：原始字符串 → [B,77] 的 int64 token IDs
    def __init__(self, merges):  # merges 是 npz 中保存的 BPE 合并规则
        """Provided: the original 49,408-token OpenCLIP byte-level BPE vocabulary."""
        values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        # 取 188 个“可直接映射为自身码点”的字节值；
        # 排除了空白/控制字符，并把 128–160 的 cp1252 控制区留到最后特殊处理。
        codes = values.copy()  # 这些字节的临时 Unicode 码点先与字节值相同
        extra = 0  # 给剩下 68 个字节从 256 开始分配新码点
        for byte in range(256):  # 遍历所有可能的字节值 0..255
            if byte not in values:  # 这个字节还没被映射
                values.append(byte)  # 追加原始字节值
                codes.append(256 + extra)  # 给它分配 256、257、… 的 Unicode 码点
                extra += 1  # 额外编号递增
        self.byte_encoder = dict(zip(values, map(chr, codes)))  # byte → 可打印字符的字典
        # 这样任何 UTF-8 字节序列都能无损表示为普通 Unicode 字符串，再交给 BPE 合并
        merges = [tuple(pair) for pair in merges]  # 把列表中的每对合并规则转成元组
        vocab = list(self.byte_encoder.values())  # 256 个单字节 token
        vocab += [value + '</w>' for value in vocab]  # 256 个“单字节 + 词尾标记”的 token
        vocab += [''.join(pair) for pair in merges]  # 每条 BPE 合并规则得到一个合并后的 token
        vocab += ['<start_of_text>', '<end_of_text>']  # 最后加入 SOT 与 EOT
        self.vocab = dict(zip(vocab, range(len(vocab))))  # token 字符串 → 词表 ID
        self.ranks = dict(zip(merges, range(len(merges))))  # 合并规则对 → 优先级（rank 越小越先合并）
        self.cache = {'<start_of_text>': '<start_of_text>', '<end_of_text>': '<end_of_text>'}
        # 特殊 token 的缓存；bpe() 原样返回它们，不会拆成字符

    def clean(self, text):  # 把用户输入文本统一成模型训练时见过的形式
        """Provided: normalize ordinary Unicode, HTML, curly quotes and ligatures."""
        text = html.unescape(html.unescape(text))  # 连续解两次 HTML 转义，处理双重转义
        c1 = {code: bytes([code]).decode('cp1252', errors='ignore') for code in range(128, 160)}
        # 把 128–159 的 cp1252 控制区字节映射到对应字符（忽略不可解码项）
        text = text.translate(c1)  # 应用上面的字符替换表
        quotes = str.maketrans({c: "'" for c in '\u2018\u2019\u201a\u201b'})
        # 四种弯单引号统一成 ASCII 单引号
        text = text.translate(quotes).translate(str.maketrans({c: '"' for c in '\u201c\u201d\u201e\u201f'}))
        # 先替换单引号；再把四种弯双引号统一成 ASCII 双引号
        ligatures = {'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi',
                     '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'}
        # 连字（ﬀ、ﬁ、ﬂ、ﬃ、ﬄ、ﬅ、ﬆ）展开成普通 ASCII 字母组合
        text = text.translate(str.maketrans(ligatures))  # 应用连字替换
        text = ''.join(unicodedata.normalize('NFKC', c) if 0xFF00 <= ord(c) <= 0xFFEF else c for c in text)
        # 只对全角字符区（U+FF00–U+FFEF）做 NFKC，比如全角字母/数字转半角；
        # 不全局 NFKC，避免改变某些 CLIP 训练时没有改变的字符形式
        text = unicodedata.normalize('NFC', text)  # 对其余字符做 NFC 组合规范化
        return ' '.join(text.split()).lower()  # 压缩连续空白为单个空格，并统一转小写

    def tokenize(self, text):  # 在没有 re 模块的前提下，做 Unicode 粗分词
        """Provided: Unicode letters, single digits, contractions and punctuation.
        Equivalent lexical grouping to CLIP's Unicode regex, without regex/ftfy.
        Normal Unicode input is supported, including Chinese and emoji.
        """
        parts, index = [], 0  # parts 收集切出的词片段；index 是当前扫描位置
        while index < len(text):  # 逐字符扫描，直到文本末尾
            if text[index].isspace():  # 当前是空白字符
                index += 1  # 跳过
                continue  # 直接看下一个字符
            special = next((s for s in ('<start_of_text>', '<end_of_text>', "'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
                            if text.startswith(s, index)), None)
            # 优先识别特殊 token 和英语缩写（'s、're 等）；这些在 CLIP 的分词规则里是单独的块
            if special:  # 当前开头确实匹配某个特殊字符串
                parts.append(special)  # 把它作为一个独立片段
                index += len(special)  # 跳过整个特殊字符串
                continue  # 继续扫描
            start = index  # 记住当前词片段的起点
            category = unicodedata.category(text[index])[0]  # 取当前字符的 Unicode 大类（L/N/P/S等）
            index += 1  # 至少消费当前字符
            if category == 'L':  # 如果是字母（包括中文等 Unicode 字母）
                while index < len(text) and unicodedata.category(text[index])[0] == 'L':
                    index += 1  # 连续字母全部并入同一个片段
            elif category != 'N':  # 不是字母、也不是数字（标点、符号、emoji 等）
                while index < len(text) and not text[index].isspace() and unicodedata.category(text[index])[0] not in ('L', 'N'):
                    index += 1  # 连续的“非空白、非字母、非数字”并入同一个片段
            # 如果 category == 'N'，上面的循环不执行，所以单个数字会单独成为一块
            parts.append(text[start:index])  # 把 [start,index) 这一段加入结果
        return parts  # 返回粗分词后的片段列表

    def bpe(self, token):  # 对单个粗分词片段执行 BPE 合并
        """Provided: repeatedly merge the adjacent pair with the lowest BPE rank."""
        if token in self.cache:  # 已经处理过这个片段
            return self.cache[token].split()  # 直接按空格拆回 token 列表
        word = tuple(token[:-1]) + (token[-1] + '</w>',)
        # 把字符串拆成字符元组；最后一个字符追加 </w>，表示“词尾”。
        # 例如 "low" → ('l','o','w</w>')，后续合并规则才能知道这里是单词结尾。
        while len(word) > 1:  # 还可以继续合并时
            pairs = set(zip(word, word[1:]))  # 枚举所有相邻对；set 去重
            pair = min(pairs, key=lambda value: self.ranks.get(value, float('inf')))
            # 在所有相邻对里找 rank 最小（优先级最高）的一对
            if pair not in self.ranks:  # 没有任何一对出现在合并表里
                break  # BPE 合并结束
            result, index = [], 0  # result 保存合并后的新序列
            while index < len(word):  # 扫描整个序列，合并所有出现的这个 pair
                if index + 1 < len(word) and (word[index], word[index + 1]) == pair:
                    result.append(word[index] + word[index + 1])  # 把相邻两个 token 拼成一个
                    index += 2  # 一次跳过两个
                else:
                    result.append(word[index])  # 不是目标对，就原样保留
                    index += 1  # 前进一个位置
            word = tuple(result)  # 更新序列，继续下一轮
        self.cache[token] = ' '.join(word)  # 缓存最终的 BPE 结果（字符串形式）
        return list(word)  # 返回 token 列表

    def token_ids(self, text):  # 原始文本 → BPE token ID 列表（不含 SOT/EOT）
        """Provided: UTF-8 bytes -> reversible Unicode symbols -> BPE -> token IDs."""
        ids = []  # 收集 token IDs
        for token in self.tokenize(self.clean(text)):  # 先清理，再做 Unicode 粗分词，逐个片段处理
            encoded = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            # 把片段的 UTF-8 每个字节映射成一个可打印 Unicode 字符，保证无损
            ids.extend(self.vocab[piece] for piece in self.bpe(encoded))
            # BPE 合并后再查词表，逐个转成整数 ID，并加入结果列表
        return ids  # 返回 token ID 列表

    def __call__(self, article):  # 对外接口；兼容字符串、字符串列表、caption/headline 字典
        """Accept a free text string, a list of strings, or a caption/headline dict."""
        if isinstance(article, dict):  # 如果传入的是单条记录字典
            article = ' '.join(str(article.get(key, '')) for key in ('caption', 'headline'))
            # 把 caption 和 headline 用空格拼接；缺失字段用空串代替
        return self.encode([article] if isinstance(article, str) else article)
        # 单个字符串包成单元素列表统一交给 encode；已经是列表就直接用

    def encode(self, texts):  # 多条文本 → [B,77] 整数矩阵
        """Provided: Build the real OpenCLIP BPE input, not the tiny lab vocabulary.
        Input: list of B arbitrary Unicode strings. Output: int64 IDs [B,77].
        Step 1: Build B rows of 77 zeros with lists and np.array(...,dtype="int64"); PAD is 0.
        Step 2: For each string, call the provided self.token_ids(text).
        Step 3: Prepend SOT=49406, append EOT=49407 to the resulting BPE IDs.
        Step 4: If length exceeds 77, keep the first 77 and set the final ID to EOT.
        Step 5: Write this sequence into the corresponding row, leaving padding 0.
        Return only tokens; the original text tower uses a causal mask, not a
        padding mask. EOT is the largest ID, so a basic loop can locate the first EOT.
        Do not use whitespace splitting, a train-only vocabulary, or CLS=2/SEP=3.
        """
        tokens = np.array([[0] * 77 for text in texts], dtype='int64')
        # 创建 [B,77] 的 int64 全零矩阵；0 同时是 PAD token ID
        for index, text in enumerate(texts):  # 逐条处理文本
            ids = [49406] + self.token_ids(text) + [49407]
            # 在 BPE ID 前加 SOT=49406，后加 EOT=49407
            ids = ids[:77]  # 最长只保留 77 个位置
            ids[-1] = 49407  # 如果被截断，强制最后一位为 EOT（保证文本有结束标记）
            tokens[index, :len(ids)] = ids  # 填入这一行；未覆盖的位置仍是 PAD=0
        return tokens  # 返回 token ID 矩阵
