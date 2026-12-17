# ============================================================================
# 【逐行注释版】download_weights.py
# 作用：从 GitHub Release 下载模型权重 openclip.npz，并校验大小和 SHA-256。
# 说明：代码逻辑与仓库根目录同名文件一致，只增加了中文逐行注释。
# ============================================================================

"""Download the OpenCLIP ViT-B/32 weights from this repository's GitHub Release and verify them."""
import hashlib  # hashlib.sha256 用来校验文件内容
import sys  # 读取命令行参数 --force
import time  # 计算耗时和下载速度
import urllib.request  # 标准库 HTTP 客户端，用来下载 Release 资产
from pathlib import Path  # 跨平台路径处理

ROOT = Path(__file__).resolve().parent  # 本脚本所在目录（仓库根目录）
TARGET = ROOT / 'openclip.npz'  # 最终保存的权重路径
URL = 'https://github.com/baiya12/openclip-numpy/releases/download/v1.0/openclip.npz'
# 权重在 GitHub Release v1.0 上的稳定下载地址
EXPECTED_SHA256 = '462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd'
# 预期 SHA-256，来自课程权重文件本身
EXPECTED_SIZE = 613030292  # 预期字节数，约 585 MiB


def sha256(path):  # 计算一个文件的 SHA-256 十六进制字符串
    digest = hashlib.sha256()  # 创建哈希对象
    with path.open('rb') as handle:  # 以二进制方式打开文件
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            # 每次读 1 MiB；读到空字节串 b'' 时停止，避免把 613 MB 一次性读进内存
            digest.update(block)  # 把这一块数据喂给哈希对象
    return digest.hexdigest()  # 返回 64 位十六进制字符串


def main():  # 主流程
    force = '--force' in sys.argv  # 命令行带 --force 时强制重新下载
    if TARGET.exists() and not force:  # 文件已存在且没有强制重下
        size = TARGET.stat().st_size  # 读取已有文件的大小
        digest = sha256(TARGET)  # 计算已有文件的 SHA-256
        if size == EXPECTED_SIZE and digest == EXPECTED_SHA256:  # 大小和内容都对
            print('openclip.npz 已存在，SHA-256 校验通过。')  # 直接结束
            return  # 不需要再下载
        print('openclip.npz 已存在但校验失败；请加 --force 重新下载。')  # 文件损坏或版本不对
        raise SystemExit(1)  # 以非零退出码退出

    partial = TARGET.with_name(TARGET.name + '.part')  # 先下载到临时文件，完成后再改名
    print('正在下载:', URL)  # 显示下载地址
    print('大小约 585 MiB，下载完成后会自动校验 SHA-256。')  # 提示体积和校验
    request = urllib.request.Request(URL, headers={'User-Agent': 'openclip-numpy-downloader'})
    # 构造请求；加上 User-Agent，避免某些服务器拒绝默认客户端
    start = time.time()  # 记录下载开始时间，用于计算速度
    try:  # 任何失败都进入 finally/except，清理临时文件
        with urllib.request.urlopen(request, timeout=600) as response, partial.open('wb') as output:
            # 打开 HTTP 响应和临时文件；timeout 是连接/读取超时（秒）
            total = int(response.headers.get('Content-Length') or EXPECTED_SIZE)
            # 优先用服务器返回的长度，拿不到就回退到已知的 EXPECTED_SIZE
            received = 0  # 已下载字节数
            next_report = 0.0  # 下一次打印进度的时间戳；0 表示第一块就打印
            while True:  # 流式读取，直到响应结束
                chunk = response.read(1024 * 1024)  # 每次读 1 MiB
                if not chunk:  # 读到 EOF
                    break  # 结束循环
                output.write(chunk)  # 把这一块写到 .part 临时文件
                received += len(chunk)  # 累计已下载字节数
                now = time.time()  # 当前时间
                if now >= next_report:  # 每 10 秒左右打印一次
                    elapsed = now - start  # 已用时间
                    speed = received / (1024 * 1024) / max(elapsed, 0.001)  # 平均速度 MiB/s
                    print(f'  {received / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MiB  '
                          f'({speed:.2f} MiB/s)', flush=True)
                    next_report = now + 10  # 下一次进度报告时间
        if partial.stat().st_size != EXPECTED_SIZE:  # 下载完后检查文件大小
            raise RuntimeError(f'文件大小不匹配: {partial.stat().st_size} != {EXPECTED_SIZE}')
        digest = sha256(partial)  # 计算临时文件的 SHA-256
        if digest != EXPECTED_SHA256:  # 检查内容哈希
            raise RuntimeError(f'SHA-256 不匹配: {digest}')
        partial.replace(TARGET)  # 校验通过才把 .part 改名为 openclip.npz（原子替换）
    except Exception:  # 捕获异常，清理下载了一半的临时文件
        if partial.exists():  # 临时文件存在就删掉
            partial.unlink()  # 防止下次误用不完整文件
        raise  # 重新抛出异常，让调用者知道失败原因
    print('完成：', TARGET)  # 下载成功
    print('SHA-256:', EXPECTED_SHA256)  # 打印校验值


if __name__ == '__main__':  # 直接运行脚本时执行 main()
    main()
