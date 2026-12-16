"""Download the OpenCLIP ViT-B/32 weights from this repository's GitHub Release and verify them."""
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / 'openclip.npz'
URL = 'https://github.com/baiya12/openclip-numpy/releases/download/v1.0/openclip.npz'
EXPECTED_SHA256 = '462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd'
EXPECTED_SIZE = 613030292


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    force = '--force' in sys.argv
    if TARGET.exists() and not force:
        size = TARGET.stat().st_size
        digest = sha256(TARGET)
        if size == EXPECTED_SIZE and digest == EXPECTED_SHA256:
            print('openclip.npz 已存在，SHA-256 校验通过。')
            return
        print('openclip.npz 已存在但校验失败；请加 --force 重新下载。')
        raise SystemExit(1)

    partial = TARGET.with_name(TARGET.name + '.part')
    print('正在下载:', URL)
    print('大小约 585 MiB，下载完成后会自动校验 SHA-256。')
    request = urllib.request.Request(URL, headers={'User-Agent': 'openclip-numpy-downloader'})
    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=600) as response, partial.open('wb') as output:
            total = int(response.headers.get('Content-Length') or EXPECTED_SIZE)
            received = 0
            next_report = 0.0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                received += len(chunk)
                now = time.time()
                if now >= next_report:
                    elapsed = now - start
                    speed = received / (1024 * 1024) / max(elapsed, 0.001)
                    print(f'  {received / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MiB  '
                          f'({speed:.2f} MiB/s)', flush=True)
                    next_report = now + 10
        if partial.stat().st_size != EXPECTED_SIZE:
            raise RuntimeError(f'文件大小不匹配: {partial.stat().st_size} != {EXPECTED_SIZE}')
        digest = sha256(partial)
        if digest != EXPECTED_SHA256:
            raise RuntimeError(f'SHA-256 不匹配: {digest}')
        partial.replace(TARGET)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise
    print('完成：', TARGET)
    print('SHA-256:', EXPECTED_SHA256)


if __name__ == '__main__':
    main()
