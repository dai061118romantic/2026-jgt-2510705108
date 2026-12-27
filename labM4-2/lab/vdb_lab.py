# -*- coding: utf-8 -*-
"""M4-2 实验二：把 57 条条款写进真正的向量库（Chroma），练三件事：
  1. 入库：向量 + 文本 + 元数据（地域 / 类型 / 生效时间）一起存
  2. 带元数据过滤的检索：先过滤再检索 vs 先检索再过滤
  3. 看库里的返回长什么样（id、距离、相似度、元数据）

用法：
    python vdb_lab.py --mode index                     # 建库（写 ./chroma_db）
    python vdb_lab.py --mode ask "小流域干流要达到几类水？" --n 3
    python vdb_lab.py --mode ask "小流域干流要达到几类水？" --where region=福建省 --n 3
    python vdb_lab.py --mode filter --q "干流和支流的水质目标分别要达到几类？" --where region=福建省
    python vdb_lab.py --mode filter                    # 跑内置的三组对照

说明：
  - Chroma 只当「向量 + 元数据」的存储与检索，向量由 embed_lab 的同一个模型算好再传进去
  - cosine 距离：Chroma 返回 distance = 1 − 余弦，下面同时打印相似度
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(HERE, "chroma_db")
COLL = "ecolab_clauses"  # collection 名须 3—63 个字符

sys.path.insert(0, HERE)
import embed_lab as el  # noqa: E402

DEFAULT_DEMOS = [
    # ① 过滤帮上忙：不过滤时 top-3 混进两条外地/项目区文件，第一名只领先 0.01
    ("考核断面设在什么位置？", {"region": "福建省"}),
    # ② 过滤帮上忙：排口档案（政策法规）混进「图层字段」的 top-3
    ("排口图层有哪些字段？", {"kind": "服务元数据"}),
    # ③ 过滤帮倒忙：把「监测频次」限定成技术指南，真正写了频次的 D07#c2 被挡在池外
    ("NDVI 多久监测一期？", {"kind": "技术指南"}),
]


def get_client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))


def where_of(f):
    """{'region':'项目区','kind':'政策法规'} → Chroma 的 where 表达式。"""
    items = [{k: v} for k, v in f.items()]
    return items[0] if len(items) == 1 else {"$and": items}


def parse_where(s):
    if not s:
        return {}
    out = {}
    for part in s.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build_index(reset=True):
    chunks = el.build_chunks(el.load_docs(), "clause")
    emb = el.get_embedder("auto")
    vecs = emb.encode([c["text"] for c in chunks])
    client = get_client()
    if reset:
        try:
            client.delete_collection(COLL)
        except Exception:
            pass
    col = client.get_or_create_collection(name=COLL, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        embeddings=vecs,
        documents=[c["text"] for c in chunks],
        metadatas=[{"doc": c["doc"], "title": c["title"], "kind": c["kind"], "region": c["region"],
                    "effective": c["effective"], "chars": c["chars"]} for c in chunks],
    )
    return client, col, emb


def show(col, qtext, where=None, n=3, emb=None):
    emb = emb or el.get_embedder("auto")
    qv = emb.encode([qtext])[0]
    kw = {"query_embeddings": [qv], "n_results": n, "include": ["documents", "metadatas", "distances"]}
    if where:
        kw["where"] = where_of(where)
    r = col.query(**kw)
    rows = []
    for id_, dist, meta, doc in zip(r["ids"][0], r["distances"][0], r["metadatas"][0], r["documents"][0]):
        rows.append({"id": id_, "sim": round(1 - dist, 3), "meta": meta, "text": doc})
    return rows


def cmd_index(a):
    client, col, emb = build_index(reset=True)
    print("collection：%s（cosine，HNSW M=16）" % COLL)
    print("条数：%d ｜ 维度：%d ｜ 磁盘：%s" % (col.count(), len(emb.encode(["x"])[0]), DB_DIR))
    sample = show(col, "小流域干流要达到几类水？", None, 1)
    print("示例返回：%s  相似度 %.3f" % (sample[0]["id"], sample[0]["sim"]))
    print("元数据：%s" % json.dumps(sample[0]["meta"], ensure_ascii=False))


def load_index():
    """库已建好就直接打开；没建过先建一次。"""
    if not os.path.isfile(os.path.join(DB_DIR, "chroma.sqlite3")):
        print("[库不存在，先建库]", file=sys.stderr)
        _, col, emb = build_index(reset=True)
        return col, emb
    client = get_client()
    return client.get_collection(COLL), el.get_embedder("auto")


def cmd_ask(a):
    col, emb = load_index()
    where = parse_where(a.where)
    rows = show(col, a.query, where or None, a.n, emb)
    print("问：%s\n过滤：%s\n" % (a.query, json.dumps(where, ensure_ascii=False) if where else "无"))
    for r in rows:
        m = r["meta"]
        print("#%d %s  相似度 %.3f  [%s｜%s｜%s]" % (
            rows.index(r) + 1, r["id"], r["sim"], m["kind"], m["region"], m["effective"]))
        print("   %s" % r["text"].replace("\n", " ")[:80])


def cmd_filter(a):
    col, emb = load_index()
    demos = [(a.q, parse_where(a.where))] if a.q else DEFAULT_DEMOS
    for qtext, where in demos:
        if not where:
            continue
        qv = emb.encode([qtext])[0]
        n = a.n
        # ① 不过滤
        raw = col.query(query_embeddings=[qv], n_results=n, include=["metadatas", "distances"])
        # ② 先检索后过滤（post-filter）：top-n 出来再按元数据筛
        kept = [i for i, m in zip(raw["ids"][0], raw["metadatas"][0])
                if all(m.get(k) == v for k, v in where.items())]
        # ③ 先过滤后检索（pre-filter）：过滤条件下推给向量库
        pre = col.query(query_embeddings=[qv], n_results=n, where=where_of(where),
                        include=["metadatas", "distances"])
        print("=" * 78)
        print("问：%s\n过滤条件：%s\n" % (qtext, json.dumps(where, ensure_ascii=False)))
        print("① 不过滤 top-%d       ：%s" % (n, "  ".join("%s(%.2f)" % (i, 1 - d) for i, d in
                                                         zip(raw["ids"][0], raw["distances"][0]))))
        print("② 检索后过滤，剩 %d 条  ：%s" % (len(kept), "  ".join(kept) or "（空）"))
        print("③ 先过滤再检索 top-%d   ：%s" % (n, "  ".join("%s(%.2f)" % (i, 1 - d) for i, d in
                                                         zip(pre["ids"][0], pre["distances"][0]))))
        if kept and len(kept) < n:
            print("   → 后过滤把 top-%d 里筛掉了 %d 条（%d 条留下）；k 设小了上下文就凑不满。" % (
                n, n - len(kept), len(kept)))
        elif not kept:
            print("   → 后过滤一条不剩。先过滤还有返回，但要核对：① 的 top-1 才写着频次，")
            print("     过滤条件把正确的那条挡在了候选池外 —— 范围限错，向量库会自信地给出次优答案。")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["index", "ask", "filter"], default="filter")
    ap.add_argument("query", nargs="?", default=None, help="ask 模式的问题（位置参数）")
    ap.add_argument("--q", default=None, help="filter 模式下的问题")
    ap.add_argument("--where", default="", help="如 region=福建省 或 kind=服务元数据,region=项目区")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "index":
        cmd_index(a)
    elif a.mode == "ask":
        if not a.query:
            ap.error("--mode ask 需要给一个问题，如：python vdb_lab.py --mode ask \"考核断面设在哪？\"")
        cmd_ask(a)
    else:
        cmd_filter(a)


if __name__ == "__main__":
    main()
