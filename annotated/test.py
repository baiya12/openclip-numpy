# ============================================================================
# 【逐行注释版】test.py
# 作用：项目的运行入口。负责加载模型和 10 条示例图库、支持 --check 数值验证、
#       支持 --text / --image 检索、交互模式，以及导出结果。
# 说明：代码逻辑与仓库根目录同名文件一致，只增加了中文逐行注释。
# ============================================================================

import os  # 用来设置 BLAS 线程数环境变量
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
# 如果用户没有设置 OPENBLAS_NUM_THREADS，就用 4 个线程；必须在导入 NumPy 之前设置
# （setdefault 只在环境变量不存在时才写入，不会覆盖用户自己的设置）

import argparse  # 解析命令行参数
import csv  # 读取完整图库的 sources.csv
import html  # 还原 HTML 实体（如 &amp;）
import json  # 读取 cases.json、保存 results.json
import math  # math.isfinite 判断 loss 是否是有限数
from pathlib import Path  # 跨平台路径操作
import shutil  # 复制检索到的图片
import numpy as np  # 数值运算
from clip import CLIP  # 本项目的模型类


class Test:  # 把“模型 + 图库 + 检索逻辑”封装到一个对象中
    def __init__(self, full_gallery=False):  # 初始化；full_gallery=True 时尝试加载 20,000 条完整图库
        self.model = CLIP()  # 加载权重、构建两个编码器、预处理器
        self.root = Path(__file__).resolve().parent  # 当前 test.py 所在目录：仓库根目录
        self.project = self.root.parent  # 上一级目录；完整模式会用到其中的 datasets/
        with (self.root / 'demo_data/cases.json').open(encoding='utf-8') as f:
            self.demo = json.load(f)  # 读取 10 条示例图库、10 个检索案例和参考元信息
        self.gallery = self.demo['gallery']  # 取出图库列表，每项含 image/caption/headline/article_id/url 等
        self.images = np.concatenate([self.model.encode_image(self.root / 'demo_data' / row['image']) for row in self.gallery])
        # 对 10 张图逐张编码，每个结果是 [1,512]；concatenate 拼成 [10,512] 图像特征矩阵
        self.texts = self.model.encode_text([row['text'] for row in self.gallery])
        # 一次性编码 10 条文本，得到 [10,512] 文本特征矩阵
        self.demo_images = self.images  # 保存示例图特征；--check 会拿它和教师参考比较
        self.demo_texts = self.texts  # 保存示例文本特征
        if full_gallery:  # 如果传入了 --full-gallery
            with (self.project / 'datasets/sources.csv').open(encoding='utf-8-sig', newline='') as f:
                sources = list(csv.DictReader(f))  # 读取课程的 20,000 条图库元数据
            self.gallery = []  # 重新构建完整图库列表
            for row in sources:  # 逐行整理成与 demo gallery 相同的字段
                caption = ' '.join(html.unescape(row['caption']).split())  # 还原 HTML 并压缩空白
                headline = ' '.join(html.unescape(row['headline']).split())  # 同上
                self.gallery.append(dict(article_id=row['article_id'], image=row['image_path'],
                                         caption=caption, headline=headline, text=caption + ' ' + headline, url=row['url']))
                # 以上为追加一条完整图库记录；text = caption + 空格 + headline
            with np.load(self.project / 'openclip_teacher/runs/current/gallery.npz', allow_pickle=False) as data:
                self.images = data['image_embeddings']  # 复用教师完整图库的图像特征，避免现场重新编码 20k 张
                self.texts = data['text_embeddings']  # 复用教师完整图库的文本特征
            self.image_root = self.project / 'datasets'  # 图片根目录：datasets/raw/images 等
        else:  # 默认模式：只用 demo_data
            self.image_root = self.root / 'demo_data'  # 示例图片根目录

    def text_to_image(self, text, top_k=1):  # 文字查询：返回最相似的 top_k 张图片
        scores = self.model.similarity(self.images, self.model.encode_text(text))[:, 0]
        # self.model.encode_text(text) 会得到 [1,512]；与 [10,512] 图库相乘得到 [10,1]；
        # [:, 0] 去掉最后一维，得到 10 个候选分数
        return self.results(scores, top_k)  # 排序并整理成结果字典列表

    def image_to_text(self, image, top_k=1):  # 图片查询：返回最相似的 top_k 条文本
        scores = self.model.similarity(self.model.encode_image(image), self.texts)[0]
        # 图像编码得到 [1,512]，与 [10,512] 文本矩阵相乘得到 [1,10]；[0] 取那一行，得到 10 个分数
        return self.results(scores, top_k)  # 排序并整理结果

    def results(self, scores, top_k):  # 把“分数数组”变成可打印/可保存的字典列表
        results = []  # 结果列表
        for index in self.model.rank(scores)[:top_k]:  # 分数降序后取前 top_k 个下标
            row = self.gallery[int(index)]  # 找出这个下标对应的图库记录
            results.append(dict(score=float(scores[index]), article_id=row['article_id'],
                                image=str(self.image_root / row['image']), caption=row['caption'],
                                headline=row['headline'], url=row['url']))
            # 保存分数、文章 ID、图片绝对/相对路径、caption、headline、原始 URL
        return results  # 返回列表；默认 top_k=1 时只有一项

    def show(self, results, kind):  # 只打印命令行需要的最简结果
        result = results[0]  # 取 Top-1
        if kind == 'text':  # 文字→图片：只输出图片路径
            print(result['image'])  # 打印图片路径，方便在文件管理器里定位
        else:  # 图片→文字：输出 caption 与 headline
            print('caption:', result['caption'])  # 打印图片描述
            print('headline:', result['headline'])  # 打印新闻标题

    def interact(self, output=None):  # 交互模式：只加载一次模型，然后反复查询
        print('直接输入文字，或粘贴图片路径。输入 q 退出。')  # 使用提示
        while True:  # 无限循环，直到用户输入退出指令
            value = input('\n你 > ').strip()  # 读一行输入，并去掉首尾空白
            if value.lower() in ('q', 'quit', 'exit'):  # 退出指令（不区分大小写）
                break  # 跳出循环
            if not value:  # 空行
                continue  # 忽略
            if value.startswith('text:'):  # 显式声明“文字查询”
                kind, value = 'text', value[5:].strip()  # 去掉 text: 前缀
            elif value.startswith('image:'):  # 显式声明“图片查询”
                kind, value = 'image', value[6:].strip()  # 去掉 image: 前缀
            else:  # 没有显式前缀：根据是不是存在的文件路径自动判断
                value = value.strip('"').strip("'")  # 去掉可能从资源管理器复制来的引号
                kind = 'image' if Path(value).is_file() else 'text'
                # 路径存在 → 图片查询；否则当作文本查询
            value = value.strip('"').strip("'")  # 再清一次引号，覆盖 text:/image: 后的带引号路径
            results = self.text_to_image(value) if kind == 'text' else self.image_to_text(value)
            # 按类型调用对应检索；每次只编码一条查询，图库特征已经缓存
            self.show(results, kind)  # 打印结果
            if output:  # 如果启动时带了 --output
                self.save(results, output / kind)  # 把本次结果导出到 text/ 或 image/ 子目录

    def save(self, results, directory):  # 把检索结果保存成文件
        directory.mkdir(parents=True, exist_ok=True)  # 创建目录（父目录不存在也一起创建）
        for rank, result in enumerate(results, 1):  # rank 从 1 开始编号
            shutil.copy2(result['image'], directory / f'{rank:02}.jpg')  # 复制图片并保留元数据
            (directory / f'{rank:02}.txt').write_text(result['caption'] + '\n' + result['headline'], encoding='utf-8')
            # 把 caption 和 headline 写成两行 UTF-8 文本
        (directory / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        # 保存完整结构（含分数、article_id、URL 等），ensure_ascii=False 让中文可读

    def run(self):  # 运行 --check 的所有数值验证和 10 个检索案例
        images, texts = self.demo_images, self.demo_texts  # 取 demo 的 [10,512] 特征
        records = self.demo['gallery']  # 10 条示例记录
        with np.load(self.root / 'demo_data/reference.npz', allow_pickle=False) as reference:
            # reference.npz 是教师独立生成的参考：token、图像嵌入、文本嵌入
            np.testing.assert_array_equal(self.model.preprocess_text([row['text'] for row in records]), reference['tokens'])
            # 最严格的 token 检查：学生 BPE 和教师 token 必须完全相等
            np.testing.assert_allclose(images, reference['image_embeddings'], rtol=5e-4, atol=5e-5)
            # 图像特征在相对误差 5e-4、绝对误差 5e-5 内一致
            np.testing.assert_allclose(texts, reference['text_embeddings'], rtol=5e-4, atol=5e-5)
            # 文本特征同理
        print('PASS: image/text embeddings agree with teacher FP32 reference')  # 数值检查通过
        loss = self.model.contrastive_loss(images, texts)  # 计算 10 对样例的对称 loss
        assert math.isfinite(loss) and loss >= 0  # 必须是有限且非负的标量
        print('PASS: symmetric CLIP loss =', loss)  # 打印实际 loss
        for case in self.demo['cases']:  # 遍历 10 个 T2I/I2T 案例
            index = case['query_index']  # 这条查询对应图库里的第 index 条
            if case['direction'] == 'text_to_image':  # 文字查询
                scores = self.model.similarity(self.images, texts[index:index + 1])[:, 0]
                # 冻结 10 张图，用第 index 条文本查询；[10,1] → [10]
            else:  # 图片查询
                scores = self.model.similarity(images[index:index + 1], self.texts)[0]
                # 冻结 10 条文本，用第 index 张图查询；[1,10] → [10]
            order = self.model.rank(scores)  # 从高到低排序
            assert self.gallery[int(order[0])]['article_id'] == case['expected_article_id'], case['case_id']
            # 断言 Top-1 的文章 ID 与案例预期一致，否则报出案例编号
            print(case['case_id'], 'PASS', self.gallery[int(order[0])]['headline'])  # 打印通过信息
        print('Passed 10/10 curated examples;', len(self.gallery), 'candidates; this is not dataset accuracy.')
        # 明确声明：10/10 只是精选样例，不是 20,000 条图库的总体准确率


def main():  # 命令行入口
    parser = argparse.ArgumentParser(description='Fine-tuned NumPy OpenCLIP image/text retrieval')
    # 创建参数解析器
    parser.add_argument('--text', help='Any text query')  # --text 后跟任意文本查询
    parser.add_argument('--image', type=Path, help='Any local image query')  # --image 后跟本地图片路径
    parser.add_argument('--full-gallery', action='store_true', help='Search 20000 candidates; restore datasets first')
    # --full-gallery 是布尔开关；需要课程完整数据集才能用
    parser.add_argument('--output', type=Path, help='Export retrieved images and captions')
    # --output 指定导出目录
    parser.add_argument('--interactive', action='store_true')  # 强制进入交互模式
    parser.add_argument('--check', action='store_true', help='Run reference and ten-case numerical checks')
    # --check 运行数值检查
    args = parser.parse_args()  # 解析终端参数
    interactive = args.interactive or (not args.check and args.text is None and args.image is None)
    # 没给 --check、也没给文字或图片查询时，默认进入交互模式
    if interactive:  # 交互模式可能需要等待模型加载
        print('正在加载模型和图片库……', flush=True)  # 立即输出提示，让用户知道程序在工作
    lab = Test(args.full_gallery)  # 加载模型和对应图库
    for kind, query in (('text', args.text), ('image', args.image)):
        # 依次检查两个可能的查询参数；两者都给了就都处理
        if query is not None:  # 这个参数没传就跳过
            results = lab.text_to_image(query) if kind == 'text' else lab.image_to_text(query)
            # 调对应的检索
            lab.show(results, kind)  # 打印 Top-1
            if args.output:  # 需要导出时
                lab.save(results, args.output / kind)  # 保存到 output/text 或 output/image
    if args.check:  # 如果要求数值检查
        lab.run()  # 跑参考检查和 10 个案例
    if interactive:  # 如果进入交互模式
        lab.interact(args.output)  # 循环读入查询


if __name__ == '__main__':  # 只有“直接运行 python test.py”时才执行这里
    try:  # 捕获练习未完成时的异常
        main()  # 执行入口
    except NotImplementedError as exc:  # 如果还残留 TODO 的 NotImplementedError
        print('Complete the indicated step, then run test.py again:', exc)
        # 友好提示第一个未完成的步骤
        raise SystemExit(2)  # 用退出码 2 表示“代码还没补完”
