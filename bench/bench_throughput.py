"""对任意兼容 /rerank 的服务做延迟/吞吐测试。

同一个脚本既能测 llama.cpp（逐条打分），也能测 MLX 批量服务，这样两边数据口径一致。

用法
----
python3 bench/bench_throughput.py \
    --url http://127.0.0.1:18081/rerank \
    --requests data/requests-50.json \
    --repeat 5 --out data/llamacpp-18081.json

python3 bench/bench_throughput.py \
    --url http://127.0.0.1:18084/rerank \
    --requests data/requests-50.json \
    --repeat 5 --out data/mlx-18084.json

可选 --limit 10 只测前 10 条候选；--concurrency 2 测并发排队。
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

TIMEOUT = 300


def one_call(url, payload):
    body = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        out = json.load(resp)
    return out, time.perf_counter() - t


def run_concurrent(url, make_payload, k):
    results = [None] * k

    def worker(i):
        try:
            results[i] = one_call(url, make_payload())
        except Exception as exc:  # noqa: BLE001
            results[i] = (None, float("nan"), str(exc))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(k)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    return results, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 条候选，0 表示全部")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--vary", action="store_true",
                    help="每次请求换一个 query，绕开 llama.cpp 的 prompt 缓存（原地重复请求会被缓存加速）")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    payload = json.load(open(args.requests, encoding="utf-8"))
    if args.limit:
        payload["documents"] = payload["documents"][: args.limit]
        payload["top_n"] = len(payload["documents"])

    counter = {"n": 0}

    def body():
        if not args.vary:
            return payload
        counter["n"] += 1
        return dict(payload, query=f"{payload['query']} (变体 {counter['n']})")

    for _ in range(args.warmup):
        one_call(args.url, body())

    if args.concurrency > 1:
        samples, wall = run_concurrent(args.url, body, args.concurrency)
        lat = sorted(s[1] for s in samples)
        tokens = (samples[0][0] or {}).get("usage", {}).get("prompt_tokens")
        result = {
            "label": args.label,
            "url": args.url,
            "docs": len(payload["documents"]),
            "prompt_tokens": tokens,
            "concurrency": args.concurrency,
            "per_request_s": [round(x, 4) for x in lat],
            "wall_s": round(wall, 4),
        }
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        times, tokens = [], None
        for _ in range(args.repeat):
            out, dt = one_call(args.url, body())
            times.append(dt)
            tokens = out.get("usage", {}).get("prompt_tokens", tokens)

        result = {
            "label": args.label,
            "url": args.url,
            "docs": len(payload["documents"]),
            "prompt_tokens": tokens,
            "concurrency": 1,
            "runs_s": [round(x, 4) for x in times],
            "mean_s": round(statistics.mean(times), 4),
            "min_s": round(min(times), 4),
            "p50_s": round(statistics.median(times), 4),
            "max_s": round(max(times), 4),
            "per_doc_ms": round(statistics.median(times) / len(payload["documents"]) * 1000, 2),
            "tokens_per_s": round(tokens / statistics.median(times)) if tokens else None,
        }
        print(json.dumps(result, ensure_ascii=False, indent=1))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
