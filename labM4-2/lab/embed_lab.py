# -*- coding: utf-8 -*-
"""M4-2 实验：把同样的 57 条条款换成向量，看检索发生了什么变化。

用法：
    python embed_lab.py --mode probe          # 向量化探针：维度、范数、语义相似度、耗时
    python embed_lab.py --mode eval           # 两套题：BM25 / 向量 / 混合(RRF)
    python embed_lab.py --mode eval --set sem # 只看语义改写题
    python embed_lab.py --mode eval --chunk fixed   # 换成 M4-1 的固定窗口切分
    python embed_lab.py --mode oos            # 域外问题：向量检索照样给 top-1
    python embed_lab.py --mode eval --backend hash  # 没有模型时的兜底（仅流程演练）
    python embed_lab.py --mode eval --detail --json > out.json

口径：
  - 语料 data/corpus.jsonl（14 篇 57 条）；题库 queries.jsonl（14 题，词面可命中）
    与 queries_sem.jsonl（13 题，口语改写，故意不出现原文关键词）
  - 向量模型：BAAI/bge-small-zh-v1.5（512 维，CLS pooling，L2 归一化后余弦=点积）
  - 混合：BM25 与向量的排名做 RRF（k=60），score = Σ 1/(60+rank)
  - 命中判定沿用 M4-1：top-k 中某块「完整包含 gold 条款」且块文本含 must 串
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODEL_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "_models", "bge-small-zh-v1.5"))


def resolve_model_dir(arg=None):
    """按顺序找模型目录：参数 → 环境变量 BGE_MODEL → 默认位置 → lab 旁边。"""
    cands = [arg, os.environ.get("BGE_MODEL"), MODEL_DIR,
             os.path.join(HERE, "_models", "bge-small-zh-v1.5"),
             os.path.join(HERE, "models", "bge-small-zh-v1.5"),
             os.path.join(HERE, "..", "_models", "bge-small-zh-v1.5")]
    for d in cands:
        if d and os.path.isfile(os.path.join(d, "config.json")):
            return os.path.abspath(d)
    return None

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")

    def ntok(s):
        return len(_ENC.encode(s, disallowed_special=()))
except Exception:  # pragma: no cover
    def ntok(s):
        return max(1, len(s) // 2)


def load_jsonl(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_docs():
    return load_jsonl("corpus.jsonl")


def load_queries(which="orig"):
    if which == "sem":
        return load_jsonl("queries_sem.jsonl")
    if which == "both":
        return load_jsonl("queries.jsonl") + load_jsonl("queries_sem.jsonl")
    return load_jsonl("queries.jsonl")


# ───────────────────────── 切分（与 M4-1 相同的两种） ─────────────────────────

def chunk_clause(doc):
    """C 条款结构化：一「条」一块，块头带 标题｜地域｜生效时间。"""
    head = "【%s｜地域：%s｜生效：%s】" % (doc["title"], doc["region"], doc["effective"])
    out = []
    for cid, t in doc["clauses"]:
        out.append({"doc": doc["id"], "text": head + "\n" + cid + " " + t, "covers": [cid]})
    return out


def chunk_fixed(doc, size=200):
    """A 固定窗口：每 200 字切一刀，无重叠。"""
    buf, segs = "", []
    for cid, t in doc["clauses"]:
        line = "%s %s" % (cid, t)
        if buf:
            buf += "\n"
        a = len(buf)
        buf += line
        segs.append((cid, a, len(buf)))
    out = []
    for i in range(0, len(buf), size):
        s, e = i, min(i + size, len(buf))
        cov = [cid for cid, a, b in segs if a < e and b > s]
        out.append({"doc": doc["id"], "text": buf[s:e], "covers": cov})
    return out


def build_chunks(docs, mode="clause"):
    chunks = []
    for d in docs:
        cs = chunk_clause(d) if mode == "clause" else chunk_fixed(d)
        lines = ["%s %s" % (cid, t) for cid, t in d["clauses"]]
        for k, c in enumerate(cs, 1):
            c["id"] = "%s#%s%d" % (d["id"], mode[0], k)
            c["kind"] = d["kind"]
            c["region"] = d["region"]
            c["effective"] = d["effective"]
            c["title"] = d["title"]
            c["chars"] = len(c["text"])
            c["full"] = [cid for cid, ln in zip([x[0] for x in d["clauses"]], lines) if ln in c["text"]]
            chunks.append(c)
    return chunks


# ───────────────────────── BM25 词面检索（同 M4-1） ─────────────────────────

_TOK = re.compile(r"[A-Za-z0-9.%]+|[\u4e00-\u9fff]+|[\u2160-\u217f]+")


def tokenize(s):
    out = []
    for m in _TOK.finditer(s):
        t = m.group(0)
        if "\u4e00" <= t[0] <= "\u9fff":
            out.append(t)
            out.extend(t[i:i + 2] for i in range(len(t) - 1))
        else:
            out.append(t.lower())
    return out


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenize(d) for d in docs]
        self.N = len(docs)
        self.avg = sum(len(t) for t in self.toks) / max(1, self.N)
        df = {}
        for t in self.toks:
            for w in set(t):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def rank(self, q):
        """返回按分数降序的 [(score, idx)]，保留全部分数>0 的块。"""
        qt = tokenize(q)
        scored = []
        for i, t in enumerate(self.toks):
            tf = {}
            for w in t:
                tf[w] = tf.get(w, 0) + 1
            s = 0.0
            for w in qt:
                if w not in tf:
                    continue
                f = tf[w]
                s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(t) / self.avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored


# ───────────────────────── 向量化后端 ─────────────────────────

class BGEEmbedder:
    """BAAI/bge-small-zh-v1.5，本地目录加载（不联网）。"""

    name = "bge-small-zh-v1.5"
    dim = 512

    def __init__(self, model_dir=None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        d = resolve_model_dir(model_dir)
        if not d:
            raise FileNotFoundError(
                "找不到向量模型目录（bge-small-zh-v1.5）\n"
                "  先运行 python fetch_model.py 下载，或用 --backend hash 兜底；\n"
                "  也可以设环境变量 BGE_MODEL 指向模型目录")
        self.model = SentenceTransformer(d, device="cpu")
        self.dir = d

    def encode(self, texts, batch_size=32):
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=False)
        return [[float(x) for x in row] for row in v]


class HashEmbedder:
    """兜底：字符 bigram 哈希到 512 维再归一化。没有任何语义能力，只保证流程能跑。"""

    name = "hash-bigram-512（兜底，无语义能力）"
    dim = 512

    def encode(self, texts, batch_size=32):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in tokenize(t):
                h = int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16)
                v[h % self.dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def get_embedder(backend):
    if backend == "hash":
        return HashEmbedder()
    try:
        return BGEEmbedder()
    except Exception as e:  # 没装库或没模型 → 退回 hash，并在第一行提示
        if backend == "bge":
            raise
        print("[提示] 向量模型不可用（%s），已退回 hash 兜底；结论仅供流程演示。\n" % str(e).splitlines()[0],
              file=sys.stderr)
        return HashEmbedder()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(sum(x * x for x in a))


# ───────────────────────── 检索与评测 ─────────────────────────

def rank_dense(chunks, chunk_vecs, qvec):
    scored = [(dot(qvec, v), i) for i, v in enumerate(chunk_vecs)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored


def rrf_fuse(lists, k=60):
    """把多路排名合成一路：score = Σ 1/(k + rank)。lists: [[(score, idx), ...], ...]"""
    agg = {}
    for lst in lists:
        for r, (_, idx) in enumerate(lst, 1):
            agg[idx] = agg.get(idx, 0.0) + 1.0 / (k + r)
    out = [(s, i) for i, s in agg.items()]
    out.sort(key=lambda x: (-x[0], x[1]))
    return out


def minmax(scores):
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [0.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def rank_linear(chunks, chunk_vecs, q, qvec, bm, alpha=0.8):
    """加权求和：score = α·向量 + (1−α)·BM25，两路分数先各自 min-max 到 0—1。"""
    hit = {i: s for s, i in bm.rank(q)}
    bm_full = [hit.get(i, 0.0) for i in range(len(chunks))]
    dn_full = [dot(qvec, v) for v in chunk_vecs]
    bn, dn = minmax(bm_full), minmax(dn_full)
    scored = [(alpha * dn[i] + (1 - alpha) * bn[i], i) for i in range(len(chunks))]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored


def is_hit(chunk, q):
    for g in q["gold"]:
        gd, gc = g.split("#")
        if gd == chunk["doc"] and gc in chunk["full"] and all(m in chunk["text"] for m in q["must"]):
            return True
    return False


def evaluate(chunks, queries, embedder, topk=3, fuse="rrf", alpha=0.8):
    texts = [c["text"] for c in chunks]
    t0 = time.time()
    cvecs = embedder.encode(texts)
    enc_chunks_s = time.time() - t0
    bm = BM25(texts)
    qvecs = embedder.encode([q["question"] for q in queries])

    if fuse == "linear":
        hybrid = lambda q, qv: rank_linear(chunks, cvecs, q["question"], qv, bm, alpha)
    else:
        hybrid = lambda q, qv: rrf_fuse([bm.rank(q["question"]), rank_dense(chunks, cvecs, qv)])
    methods = {
        "bm25": lambda q, qv: bm.rank(q["question"]),
        "dense": lambda q, qv: rank_dense(chunks, cvecs, qv),
        "hybrid": hybrid,
    }
    res = {}
    for name, fn in methods.items():
        rows = []
        for q, qv in zip(queries, qvecs):
            ranked = fn(q, qv)
            rank, hitidx = 0, []
            for r, (s, idx) in enumerate(ranked, 1):
                if is_hit(chunks[idx], q):
                    rank = r
                    break
            top = ranked[:topk]
            hitidx = [i for _, i in top]
            ctx = ntok("\n".join(texts[i] for i in hitidx))
            rows.append({
                "qid": q["qid"], "question": q["question"], "gold": q["gold"],
                "rank": rank, "hit1": rank == 1, "hit3": 1 <= rank <= topk,
                "ctx_tokens": ctx,
                "top": [{"id": chunks[i]["id"], "score": round(s, 4)} for s, i in top],
            })
        n = len(queries)
        res[name] = {
            "method": name, "queries": n,
            "hit1": sum(1 for r in rows if r["hit1"]),
            "hit3": sum(1 for r in rows if r["hit3"]),
            "mrr": round(sum((1.0 / r["rank"]) if r["rank"] else 0.0 for r in rows) / n, 3),
            "ctx_tokens_avg": round(sum(r["ctx_tokens"] for r in rows) / n, 1),
            "rows": rows,
        }
    meta = {"embedder": embedder.name, "dim": getattr(embedder, "dim", None),
            "chunks": len(chunks), "chunk_mode": chunks[0]["id"] if chunks else "",
            "encode_chunks_s": round(enc_chunks_s, 2),
            "encode_q_s": round(time.time() - t0 - enc_chunks_s, 2)}
    return res, meta


# ───────────────────────── 探针与域外题 ─────────────────────────

PAIRS = [
    ("排口拆除", "已有排口一律在2026年12月底前完成拆除或迁出", "水源保护区里以前就有的出水口，最晚什么时候要拆掉或挪走？"),
    ("汛期加密监测", "遇汛期橙色及以上预警时按应急预案加密监测", "下暴雨发布预警以后，水质要多测几次？"),
    ("植被恢复", "修复措施包括植被恢复、岸带缓冲带建设", "生态修复工程里要干哪些活？复绿、河岸绿化带都算吗？"),
    ("投诉热点", "同一汇水区范围内同类投诉达到5件及以上", "同一个小区里好多人都在反映同一件事"),
    ("在线监测", "须安装化学需氧量、氨氮在线监测设备，并与区生态环境监测平台联网", "排水量大的口子要装仪器自动记录水质，还得把数据传到监管平台"),
]
NEG = "今天菜市场的白菜多少钱一斤？"

OOS = [
    "这片水库适合养什么品种的鱼？",
    "项目区明天会不会下雨？",
    "土壤里镉超标了种什么花可以吸走？",
]


def probe(embedder, chunks):
    print("后端：%s ｜ 维度：%d" % (embedder.name, getattr(embedder, "dim", 0)))
    texts = [c["text"] for c in chunks]
    t0 = time.time()
    vecs = embedder.encode(texts)
    dt = time.time() - t0
    print("编码 %d 块：%.2f 秒（%.0f 块/秒，CPU）｜每块 %d 维" % (len(texts), dt, len(texts) / max(dt, 1e-6), len(vecs[0])))
    ns = [norm(v) for v in vecs]
    print("L2 范数：min %.4f / max %.4f（归一化后应≈1）" % (min(ns), max(ns)))
    print("单块存储：%d 维 × 4 字节(fp32) = %.1f KB；57 块 ≈ %.0f KB\n" % (
        len(vecs[0]), len(vecs[0]) * 4 / 1024, 57 * len(vecs[0]) * 4 / 1024))

    # 同一句话的两种写法 vs 与「八竿子打不着」的句子
    orig = [p[1] for p in PAIRS]
    para = [p[2] for p in PAIRS]
    negs = [NEG] * len(PAIRS)
    ov, pv, nv = embedder.encode(orig), embedder.encode(para), embedder.encode(negs)
    neg_self = [dot(ov[i], ov[(i + 2) % len(orig)]) for i in range(len(orig))]
    print("句对余弦相似度：")
    print("%-14s %12s %12s %12s" % ("例子", "同义改写", "无关基线", "无关问句"))
    for i, p in enumerate(PAIRS):
        print("%-14s %12.3f %12.3f %12.3f" % (p[0], dot(ov[i], pv[i]), neg_self[i], dot(ov[i], nv[i])))
    print("基线取另一条无关条款；可见相关与无关之间只隔 0.1~0.2 —— 绝对值不能当概率，只能比大小。\n")


def oos(embedder, chunks):
    texts = [c["text"] for c in chunks]
    vecs = embedder.encode(texts)
    qv = embedder.encode(OOS)
    print("域外问题（语料里没有答案）：向量检索照样返回 top-1\n")
    for q, v in zip(OOS, qv):
        ranked = rank_dense(chunks, vecs, v)
        s, i = ranked[0]
        print("问：%s" % q)
        print("  top-1  余弦 %.3f  %s  %s" % (s, chunks[i]["id"], chunks[i]["title"]))
        print("  次名   余弦 %.3f" % ranked[1][0])
    print("\n没有相似度阈值，就没有「拒答」：余弦 0.45 在这种模型里已经算相当相关。")


# ───────────────────────── 入口 ─────────────────────────

SETS = {"orig": "词面题（M4-1 的 14 题）", "sem": "语义改写题（13 题）", "both": "两套合并（27 题）"}
NAMES = {"bm25": "BM25 词面", "dense": "向量检索", "hybrid": "混合（RRF k=60）"}


def run_eval(args, embedder):
    docs = load_docs()
    chunks = build_chunks(docs, args.chunk)
    out = {}
    for s in (["orig", "sem"] if args.set == "both" else [args.set]):
        queries = load_queries(s)
        res, meta = evaluate(chunks, queries, embedder, args.topk, fuse=args.fuse, alpha=args.alpha)
        out[s] = {"meta": meta, "methods": res}
        if args.json:
            continue
        print("=" * 78)
        print("题库：%s ｜ 切分：%s ｜ 块数：%d ｜ 后端：%s（%d 维）" % (
            SETS[s], args.chunk, len(chunks), embedder.name, getattr(embedder, "dim", 0)))
        names = dict(NAMES)
        names["hybrid"] = ("混合（RRF k=60）" if args.fuse == "rrf"
                           else "混合（线性 α=%.1f）" % args.alpha)
        print("%-20s %6s %6s %6s %8s" % ("检索方式", "H@1", "R@3", "MRR", "均tok"))
        for m in ("bm25", "dense", "hybrid"):
            r = res[m]
            print("%-20s %4d/%-2d %4d/%-2d %6.3f %8.0f" % (
                names[m], r["hit1"], r["queries"], r["hit3"], r["queries"], r["mrr"], r["ctx_tokens_avg"]))
        miss = []
        for m in ("bm25", "dense", "hybrid"):
            m1 = [x["qid"] for x in res[m]["rows"] if not x["hit1"]]
            miss.append("%s 未中 H@1: %s" % (names[m], ", ".join(m1) or "无"))
        print("\n".join("  " + x for x in miss))
        if args.detail:
            print("\n逐题 gold 排名（bm25 / dense / hybrid）：")
            for i, q in enumerate(queries):
                print("  %s  %-3s/%-3s/%-3s  %s" % (
                    q["qid"],
                    res["bm25"]["rows"][i]["rank"] or "-",
                    res["dense"]["rows"][i]["rank"] or "-",
                    res["hybrid"]["rows"][i]["rank"] or "-",
                    q["question"][:34]))
            print("\n各法 top-3：")
            for m in ("bm25", "dense", "hybrid"):
                print(" ", names[m])
                for r in res[m]["rows"]:
                    print("   %s  %s" % (r["qid"], "  ".join("%s(%.2f)" % (t["id"], t["score"]) for t in r["top"])))
        print()
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "eval", "oos"], default="eval")
    ap.add_argument("--backend", choices=["auto", "bge", "hash"], default="auto")
    ap.add_argument("--chunk", choices=["clause", "fixed"], default="clause")
    ap.add_argument("--set", choices=["orig", "sem", "both"], default="both")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--fuse", choices=["rrf", "linear"], default="rrf", help="混合方式：RRF 或加权求和")
    ap.add_argument("--alpha", type=float, default=0.8, help="线性融合时向量的权重")
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    emb = get_embedder(a.backend)
    if a.mode != "probe":
        print("[加载 %s 用时 %.1fs]" % (emb.name, time.time() - t0), file=sys.stderr)
    docs = load_docs()
    if a.mode == "probe":
        probe(emb, build_chunks(docs, "clause"))
    elif a.mode == "oos":
        oos(emb, build_chunks(docs, "clause"))
    else:
        run_eval(a, emb)


if __name__ == "__main__":
    main()
