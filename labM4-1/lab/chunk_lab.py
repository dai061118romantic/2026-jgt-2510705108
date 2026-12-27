# -*- coding: utf-8 -*-
"""M4-1 实验：同一份语料、同一套词面检索，只换切分方式，看检索结果差多少。

用法：
    python chunk_lab.py                       # 三种切分全跑，打印对照表
    python chunk_lab.py --mode clause --show Q05   # 看某个问题 top-3 块长什么样
    python chunk_lab.py --json > out.json     # 导出全部指标

口径：
  - 语料 data/corpus.jsonl（14 篇，66 条），问题 data/queries.jsonl（14 题，gold 为答案所在条款）
  - 检索用 BM25（词面），中文按「整词 + 字 bigram」切；不涉及向量模型（M4-2 才讲）
  - 命中判定：top-k 中任一块「覆盖了 gold 条款」且「块文本里真的有答案串 must」
"""
import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")

    def ntok(s):
        return len(_ENC.encode(s, disallowed_special=()))
except Exception:  # pragma: no cover
    def ntok(s):
        return max(1, len(s) // 2)


def load_docs():
    with open(os.path.join(DATA, "corpus.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_queries():
    with open(os.path.join(DATA, "queries.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ───────────────────────── 三种切分 ─────────────────────────

def chunk_fixed(doc, size=200):
    """A. 固定窗口：每 200 字切一刀，不考虑段落与条款边界，无重叠。"""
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
        out.append({"doc": doc["id"], "kind": "fixed", "text": buf[s:e], "covers": cov})
    return out


def chunk_para(doc, size=600, overlap=150):
    """B. 段落感知：教材 geo_aware_chunk 的段级版（按条换行当段，600 字、150 字重叠）。"""
    lines = [("%s %s" % (cid, t), cid) for cid, t in doc["clauses"]]
    out, cur, cur_len, cur_cov = [], [], 0, []

    def flush():
        if cur:
            out.append({"doc": doc["id"], "kind": "para", "text": "\n".join(cur),
                        "covers": list(dict.fromkeys(cur_cov))})

    for line, cid in lines:
        if cur_len + len(line) > size and cur:
            flush()
            whole = "\n".join(cur)
            tail = whole[-overlap:]
            cur, cur_len = [tail], len(tail)
            cur_cov = list(cur_cov)
        cur.append(line)
        cur_len += len(line) + 1
        cur_cov.append(cid)
    flush()
    return out


def chunk_clause(doc):
    """C. 条款结构化：一「条」一块，块头带 标题｜地域｜生效时间（元数据写进块里）。"""
    head = "【%s｜地域：%s｜生效：%s】" % (doc["title"], doc["region"], doc["effective"])
    out = []
    for cid, t in doc["clauses"]:
        out.append({"doc": doc["id"], "kind": "clause", "text": head + "\n" + cid + " " + t,
                    "covers": [cid]})
    return out


def build_chunks(docs, mode):
    chunks = []
    for d in docs:
        if mode == "fixed":
            cs = chunk_fixed(d)
        elif mode == "para":
            cs = chunk_para(d)
        else:
            cs = chunk_clause(d)
        lines = [("%s %s" % (cid, t)) for cid, t in d["clauses"]]
        for k, c in enumerate(cs, 1):
            c["id"] = "%s#%s%d" % (d["id"], mode[:1], k)
            c["chars"] = len(c["text"])
            c["full"] = [cid for cid, ln in zip([x[0] for x in d["clauses"]], lines) if ln in c["text"]]
            c["cut"] = [x for x in c["covers"] if x not in c["full"]]
            chunks.append(c)
    return chunks


# ───────────────────────── BM25 词面检索 ─────────────────────────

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

    def search(self, q, k=3):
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
            scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [(s, i) for s, i in scored[:k] if s > 0]


# ───────────────────────── 评测 ─────────────────────────

def is_hit(chunk, q):
    """命中 = 覆盖 gold 条款 且 块里有答案串。"""
    for g in q["gold"]:
        gd, gc = g.split("#")
        if gd == chunk["doc"] and gc in chunk["full"] and all(m in chunk["text"] for m in q["must"]):
            return True
    return False


def evaluate(docs, queries, mode, topk=3):
    chunks = build_chunks(docs, mode)
    bm = BM25([c["text"] for c in chunks])
    rows = []
    for q in queries:
        res = bm.search(q["question"], k=topk)
        rank = 0
        for r, (score, idx) in enumerate(res, 1):
            if is_hit(chunks[idx], q):
                rank = r
                break
        rows.append({
            "qid": q["qid"], "question": q["question"], "gold": q["gold"],
            "rank": rank,
            "hit1": rank == 1, "hit3": 1 <= rank <= topk,
            "top": [{"id": chunks[i]["id"], "score": round(s, 3),
                     "covers": chunks[i]["covers"], "chars": chunks[i]["chars"]} for s, i in res],
        })
    n = len(queries)
    hit1 = sum(1 for r in rows if r["hit1"])
    hit3 = sum(1 for r in rows if r["hit3"])
    mrr = sum((1.0 / r["rank"]) if r["rank"] else 0.0 for r in rows) / n
    ctx_toks = []
    for r in rows:
        txt = "\n".join(chunks[i]["text"] for _, i in bm.search(r["question"], k=topk))
        ctx_toks.append(ntok(txt))
    chars = [c["chars"] for c in chunks]
    cut = sum(len(c["cut"]) for c in chunks)
    return {
        "mode": mode, "chunks": len(chunks), "cut_clauses": cut,
        "avg_chars": round(sum(chars) / len(chars), 1),
        "max_chars": max(chars),
        "queries": n,
        "hit1": hit1, "hit3": hit3, "recall3": round(hit3 / n, 4),
        "mrr": round(mrr, 3),
        "ctx_tokens": ctx_toks,
        "ctx_tokens_avg": round(sum(ctx_toks) / n, 1),
        "rows": rows,
        "chunk_list": chunks,
    }


LABEL = {"fixed": "A 固定窗口 200 字 / 0 重叠",
         "para": "B 段落感知 600 字 / 150 重叠",
         "clause": "C 条款结构化（一 条 一块 + 块头元数据）"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fixed", "para", "clause", "all"], default="all")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--show", default=None, help="打印某题（如 Q05）在所选 mode 下的 top-k 块")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    docs, queries = load_docs(), load_queries()
    modes = ["fixed", "para", "clause"] if a.mode == "all" else [a.mode]

    if a.show:
        mode = modes[0]
        chunks = build_chunks(docs, mode)
        bm = BM25([c["text"] for c in chunks])
        q = next(q for q in queries if q["qid"] == a.show)
        print("问题：%s\n切分：%s" % (q["question"], LABEL[mode]))
        for r, (s, i) in enumerate(bm.search(q["question"], k=a.topk), 1):
            c = chunks[i]
            print("\n#%d  %s  score=%.2f  %d 字  covers=%s  %s" % (
                r, c["id"], s, c["chars"], ",".join(c["covers"]), "命中" if is_hit(c, q) else ""))
            print(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))
        return

    out = {"chunk_counts": {}, "empty_recall": 0}
    results = []
    for m in modes:
        r = evaluate(docs, queries, m, a.topk)
        results.append(r)
        out["chunk_counts"][m] = r["chunks"]
        out["empty_recall"] += sum(1 for x in r["rows"] if x["rank"] == 0)
    if a.json:
        slim = [{k: v for k, v in r.items() if k != "chunk_list"} for r in results]
        print(json.dumps({"modes": slim, "chunk_counts": out["chunk_counts"]}, ensure_ascii=False, indent=1))
        return

    print("语料 %d 篇 / %d 条，问题 %d 个，top-%d（BM25 词面检索，tiktoken cl100k）\n" %
          (len(docs), sum(len(d["clauses"]) for d in docs), len(queries), a.topk))
    print("%-34s %4s %5s %5s %5s %5s %5s %5s %8s" %
          ("切分方式", "块数", "均长", "切断条", "H@1", "R@3", "MRR", "上下文", "均tok"))
    for r in results:
        print("%-34s %4d %5.0f %5d %3d/%-2d %3d/%-2d %5.3f %5.0f %8.0f" % (
            LABEL[r["mode"]], r["chunks"], r["avg_chars"], r["cut_clauses"],
            r["hit1"], r["queries"], r["hit3"], r["queries"], r["mrr"],
            r["ctx_tokens_avg"] / 1000, r["ctx_tokens_avg"]))
    print("\n未命中的题：")
    for r in results:
        miss = [x["qid"] for x in r["rows"] if x["rank"] == 0]
        print("  %-32s %s" % (LABEL[r["mode"]], ", ".join(miss) or "无"))


if __name__ == "__main__":
    main()
