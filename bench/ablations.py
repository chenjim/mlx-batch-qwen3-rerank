"""两个容易踩的坑的可复现实验：prompt 模板、数值精度。

只依赖 MLX 和模型本身，不需要起服务。跑完把结论写进 data/ablations.json。

实验 1（模板）：Qwen3-Reranker 的 chat template 末尾有一段空的 think 块。
  用「少了 think 块」的模板打分，和正确模板比排序，差多少？

实验 2（精度）：模型输出是 bf16，logits 在 10 量级上的间距约 0.06。
  - naive: 直接对 bf16 logits 做 softmax
  - fp32-logits: 先把 logits 转 fp32 再 softmax
  - fp32-head: 不算词表维度，只取最后 hidden state 与 (w_yes-w_no) 做点积（推荐）
  比较三者的分数分辨力（有多少条候选同分）。

用法
----
python3 bench/ablations.py --cases data/parity_cases.json --out data/ablations.json
"""
import argparse
import json

import mlx.core as mx
from mlx_lm import load

MODEL = "Qwen/Qwen3-Reranker-0.6B"

GOOD_TMPL = (
    "<|im_start|>system\n"
    'Judge whether the Document meets the requirements based on the Query and the '
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
    "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
    "<Query>: {query}\n"
    "<Document>: {document}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

# 最初没有对齐时用的模板：结尾直接到 assistant，缺 <think> 块。
BAD_TMPL = (
    "<|im_start|>system\n"
    'Judge whether the Document meets the requirements based on the Query and the '
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
    "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
    "<Query>: {query}\n"
    "<Document>: {document}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/parity_cases.json")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--similar", default="data/requests-50.json",
                    help="同质候选集，用来观察精度问题被放大的效果")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases = json.load(open(args.cases, encoding="utf-8"))
    docs, queries = cases["documents"], cases["queries"]

    model, tokenizer_wrap = load(args.model)
    tok = tokenizer_wrap._tokenizer
    inner = model.model
    head = model.lm_head.weight if getattr(model, "lm_head", None) is not None \
        else model.model.embed_tokens.weight
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    wdiff = head[yes].astype(mx.float32) - head[no].astype(mx.float32)
    mx.eval(wdiff)

    def encode_batch(tmpl, query, batch_docs):
        seqs = [tok.encode(tmpl.replace("{query}", query).replace("{document}", d),
                           add_special_tokens=False) for d in batch_docs]
        lengths = [len(s) for s in seqs]
        width = max(lengths)
        ids = mx.array([s + [pad] * (width - len(s)) for s in seqs], dtype=mx.int32)
        last_idx = mx.array([n - 1 for n in lengths], dtype=mx.int32)
        return ids, last_idx

    def score_all(tmpl, query):
        ids, last_idx = encode_batch(tmpl, query, docs)
        hidden = inner(ids)
        last = mx.take_along_axis(hidden, last_idx[:, None, None], axis=1)[:, 0, :]
        # 三种口径都从同一份 bf16 hidden / logits 出发
        logits = model(ids)  # [B, L, V] bf16
        last_logits = mx.take_along_axis(logits, last_idx[:, None, None], axis=1)[:, 0, :]
        pair_bf16 = mx.stack([last_logits[:, no], last_logits[:, yes]], axis=1)
        s_naive = mx.softmax(pair_bf16, axis=1)[:, 1]
        s_fp32_logits = mx.softmax(pair_bf16.astype(mx.float32), axis=1)[:, 1]
        s_head = mx.sigmoid(last.astype(mx.float32) @ wdiff)
        mx.eval(s_naive, s_fp32_logits, s_head)
        return ([float(x) for x in s_naive],
                [float(x) for x in s_fp32_logits],
                [float(x) for x in s_head])

    template_rho = []
    distinct = {"naive_bf16_softmax": [], "fp32_logits_softmax": [], "fp32_head": []}
    for q in queries:
        bad, _, _ = score_all(BAD_TMPL, q)
        good, fp32_logits, head_scores = score_all(GOOD_TMPL, q)
        template_rho.append(spearman(bad, good))
        distinct["naive_bf16_softmax"].append(len(set(good)))
        distinct["fp32_logits_softmax"].append(len(set(fp32_logits)))
        distinct["fp32_head"].append(len(set(head_scores)))

    result = {
        "docs_per_query": len(docs),
        "queries": len(queries),
        "template": {
            "bad_vs_good_mean_spearman": round(sum(template_rho) / len(template_rho), 4),
            "per_query": [round(x, 4) for x in template_rho],
        },
        "precision_distinct_scores": {
            k: {"per_query": v, "mean": round(sum(v) / len(v), 2)} for k, v in distinct.items()
        },
    }

    # 同质候选（吞吐测试集）会把精度问题放大：分数挤在一起，量化台阶直接吃掉排序信息。
    if args.similar:
        payload = json.load(open(args.similar, encoding="utf-8"))
        docs = payload["documents"]
        q = payload["query"]
        naive, fp32_logits, head_scores = score_all(GOOD_TMPL, q)
        result["precision_on_similar_docs"] = {
            "docs": len(docs),
            "naive_bf16_softmax": {
                "distinct": len(set(naive)),
                "spearman_vs_fp32_head": round(spearman(naive, head_scores), 4),
            },
            "fp32_logits_softmax": {"distinct": len(set(fp32_logits))},
            "fp32_head": {"distinct": len(set(head_scores))},
            "score_range": [round(min(head_scores), 6), round(max(head_scores), 6)],
        }

    print(json.dumps(result, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
