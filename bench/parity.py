"""对比两个 rerank 服务的排序一致性。

同一批 (query, documents) 分别打分，比较 Spearman 秩相关、top-k 集合重合度、
以及分数的绝对偏差。用来判断新实现能不能替换旧实现。

用法
----
python3 bench/parity.py \
    --a http://127.0.0.1:18081/rerank \
    --b http://127.0.0.1:18084/rerank \
    --cases data/parity_cases.json --out data/parity.json
"""
import argparse
import json
import time
import urllib.request

TIMEOUT = 300


def call(url, query, docs):
    body = json.dumps(
        {"query": query, "documents": docs, "top_n": len(docs)}, ensure_ascii=False
    ).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        out = json.load(resp)
    dt = time.perf_counter() - t
    scores = [0.0] * len(docs)
    for item in out["results"]:
        scores[item["index"]] = item["relevance_score"]
    return scores, dt


def ranks(values):
    """平均秩（处理并列），用于 Spearman。"""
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


def topk(scores, k):
    return set(sorted(range(len(scores)), key=lambda i: -scores[i])[:k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="基准服务，例如 llama.cpp")
    ap.add_argument("--b", required=True, help="对比服务，例如 MLX 批量")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases = json.load(open(args.cases, encoding="utf-8"))
    docs, queries = cases["documents"], cases["queries"]

    rows = []
    print(f"| 查询 | Spearman | top{args.topk} 重合 | A 耗时 | B 耗时 | 最大分差 |")
    print("|---|---|---|---|---|---|")
    for q in queries:
        a, ta = call(args.a, q, docs)
        b, tb = call(args.b, q, docs)
        rho = spearman(a, b)
        overlap = len(topk(a, args.topk) & topk(b, args.topk))
        maxdiff = max(abs(x - y) for x, y in zip(a, b))
        rows.append({
            "query": q,
            "spearman": round(rho, 4),
            "topk_overlap": overlap,
            "a_ms": round(ta * 1000, 1),
            "b_ms": round(tb * 1000, 1),
            "max_abs_diff": round(maxdiff, 6),
            "a_top": sorted(topk(a, args.topk)),
            "b_top": sorted(topk(b, args.topk)),
        })
        print(f"| {q} | {rho:.3f} | {overlap}/{args.topk} | {ta*1000:.0f} ms | "
              f"{tb*1000:.0f} ms | {maxdiff:.6f} |")

    summary = {
        "queries": len(rows),
        "docs": len(docs),
        "topk": args.topk,
        "mean_spearman": round(sum(r["spearman"] for r in rows) / len(rows), 4),
        "mean_topk_overlap": round(sum(r["topk_overlap"] for r in rows) / len(rows), 2),
        "mean_a_ms": round(sum(r["a_ms"] for r in rows) / len(rows), 1),
        "mean_b_ms": round(sum(r["b_ms"] for r in rows) / len(rows), 1),
    }
    print()
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
