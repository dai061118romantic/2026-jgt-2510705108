# -*- coding: utf-8 -*-
"""下载本实验用的向量模型 BAAI/bge-small-zh-v1.5（从 ModelScope 镜像站，无需翻墙）。

用法：
    python fetch_model.py                # 下到 lab/_models/bge-small-zh-v1.5/
    python fetch_model.py --dir D:/models/bge   # 指定目录，再设环境变量 BGE_MODEL 指向它

说明：
  - 约 95 MB（model.safetensors），教室网络 1—2 分钟；已下过的文件自动跳过
  - 用到：sentence-transformers + PyTorch（CPU 即可），本实验在 8 核 CPU 上加载约 20—50 秒
"""
import argparse
import os
import time
import urllib.request

REPO = "BAAI/bge-small-zh-v1.5"
BASE = "https://www.modelscope.cn/models/%s/resolve/master/" % REPO
FILES = [
    "config.json", "config_sentence_transformers.json", "configuration.json",
    "modules.json", "sentence_bert_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors",
    "1_Pooling/config.json",
]


def fetch(url, dst, retry=3):
    for k in range(retry):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (course-lab)"})
            with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
                while True:
                    buf = r.read(1 << 16)
                    if not buf:
                        break
                    f.write(buf)
            return True
        except Exception as e:  # pragma: no cover
            print("  重试 %d/3：%s" % (k + 1, e))
            time.sleep(1.5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "_models", "bge-small-zh-v1.5"))
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    print("目标目录：%s" % a.dir)
    for rel in FILES:
        dst = os.path.join(a.dir, rel)
        if os.path.isfile(dst) and os.path.getsize(dst) > 0:
            print("  已有 %-28s %.1f KB" % (rel, os.path.getsize(dst) / 1024))
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        t0 = time.time()
        ok = fetch(BASE + rel, dst)
        if not ok:
            print("  失败：%s（检查网络后重跑本脚本）" % rel)
            raise SystemExit(1)
        print("  下载 %-28s %.1f KB  %.1fs" % (rel, os.path.getsize(dst) / 1024, time.time() - t0))
    print("完成。运行 embedding 实验：python embed_lab.py --mode eval")


if __name__ == "__main__":
    main()
