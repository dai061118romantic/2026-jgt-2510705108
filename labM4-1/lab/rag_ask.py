# -*- coding: utf-8 -*-
"""M4-1 实验（真模型）：同一组 14 个问题，闭卷答一次、开卷（RAG）答一次。

用法：
    python rag_ask.py                 # 闭卷 + 开卷 各跑一遍，打印对照表
    python rag_ask.py --mode close    # 只跑闭卷
    python rag_ask.py --topk 3        # 开卷召回几个块（默认 3）
    python rag_ask.py --json > out.json

口径：
  - 模型 DeepSeek deepseek-flash（非思考），需环境变量 DS_API_KEY
  - 开卷用 chunk_lab 的「条款结构化」切分 + BM25 检索 top-k，检索结果拼成 [来源n] 交给模型
  - 判分是规则判定：答案含 must 串 = 对；出现「不知道/无法确定」类措辞 = 弃权；其余 = 错
  - 一次运行有波动（模型措辞、引用位置），判分只认 must 串，不看措辞
"""
import argparse
import json
import os
import time

import chunk_lab as C
import llm_client


def retrieve(question, topk=3, chunk_mode="clause"):
    docs = C.load_docs()
    chunks = C.build_chunks(docs, chunk_mode)
    bm = C.BM25([c["text"] for c in chunks])
    return [chunks[i] for _, i in bm.search(question, k=topk)]


def build_open_prompt(question, hits):
    ctx = "\n".join("[来源%d] %s" % (i, c["text"].replace("\n", " ")) for i, c in enumerate(hits, 1))
    return ("资料：\n%s\n\n问题：%s" % (ctx, question))


CLOSE_SYS = ("你是生态环境领域的专业助手。回答要简洁，直接给出具体数值、时限或要点，不超过 60 字；"
             "如果不确定就只回答「不知道」，不要编造。")
OPEN_SYS = ("你是生态环境领域的专业助手。只能依据下面给出的资料回答问题，资料里没写的内容就回答「无法确定」。"
            "答案不超过 80 字，并在句末标注引用的来源编号，例如 [来源1]；不要使用资料之外的知识。")


ABSTAIN = ("不知道", "无法确定", "不确定", "无法回答", "未提及", "没有提及", "资料未", "未说明", "无法得知")


def judge(ans, q):
    flat = ans.replace(" ", "").replace("\n", "")
    if all(m.replace(" ", "") in flat for m in q["must"]):
        return "ok"
    if any(k in ans for k in ABSTAIN):
        return "abstain"
    return "wrong"


def run(mode, queries, topk, chunk_mode="clause"):
    rows, t0 = [], time.time()
    for q in queries:
        if mode == "close":
            msgs = [{"role": "system", "content": CLOSE_SYS}, {"role": "user", "content": q["question"]}]
            hits = []
        else:
            hits = retrieve(q["question"], topk, chunk_mode)
            msgs = [{"role": "system", "content": OPEN_SYS},
                    {"role": "user", "content": build_open_prompt(q["question"], hits)}]
        r = llm_client.chat(msgs, max_tokens=220)
        ans = (r["content"] or "").strip()
        rows.append({
            "qid": q["qid"], "question": q["question"], "answer": ans,
            "verdict": judge(ans, q),
            "cited": "[来源" in ans,
            "prompt_tokens": r["usage"]["prompt_tokens"],
            "completion_tokens": r["usage"]["completion_tokens"],
            "hits": [h["id"] for h in hits],
            "hit_gold": any(C.is_hit(h, q) for h in hits),
            "latency_s": round(r["latency_s"], 2),
        })
    n = len(rows)
    return {
        "mode": mode, "chunk": chunk_mode, "model": llm_client.DEFAULT_MODEL, "queries": n,
        "ok": sum(1 for x in rows if x["verdict"] == "ok"),
        "wrong": sum(1 for x in rows if x["verdict"] == "wrong"),
        "abstain": sum(1 for x in rows if x["verdict"] == "abstain"),
        "cited": sum(1 for x in rows if x["cited"]),
        "prompt_tokens_avg": round(sum(x["prompt_tokens"] for x in rows) / n, 1),
        "prompt_tokens_total": sum(x["prompt_tokens"] for x in rows),
        "seconds": round(time.time() - t0, 1),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["close", "open", "both"], default="both")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--chunk", choices=["clause", "para", "fixed"], default="clause")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    queries = C.load_queries()
    out = {}
    if a.mode in ("close", "both"):
        out["close"] = run("close", queries, a.topk)
    if a.mode in ("open", "both"):
        out["open"] = run("open", queries, a.topk, a.chunk)
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return

    for k, name in (("close", "闭卷（不检索，只凭模型内部知识）"), ("open", "开卷（RAG：条款切分 + BM25 top-%d 拼接）" % a.topk)):
        if k not in out:
            continue
        r = out[k]
        print("\n%s" % name)
        print("  对 %d ｜ 错 %d ｜ 弃权 %d ｜ 引用来源 %d / %d ｜ 均输入 %s token ｜ %.1f s" % (
            r["ok"], r["wrong"], r["abstain"], r["cited"], r["queries"],
            format(int(r["prompt_tokens_avg"]), ","), r["seconds"]))
        for x in r["rows"]:
            print("  %s %-4s %s %s" % (x["qid"], {"ok": "对", "wrong": "错", "abstain": "弃权"}[x["verdict"]],
                                       "引" if x["cited"] else "  ", x["answer"].replace("\n", " ")[:64]))
    if "close" in out and "open" in out:
        print("\n逐题对照：")
        c = {x["qid"]: x for x in out["close"]["rows"]}
        for x in out["open"]["rows"]:
            print("  %s  闭卷=%-4s 开卷=%-4s 开卷召回命中=%s" % (
                x["qid"], {"ok": "对", "wrong": "错", "abstain": "弃权"}[c[x["qid"]]["verdict"]],
                {"ok": "对", "wrong": "错", "abstain": "弃权"}[x["verdict"]],
                "是" if x["hit_gold"] else "否"))


if __name__ == "__main__":
    main()
