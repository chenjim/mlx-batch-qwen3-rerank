"""Qwen3-Reranker-0.6B 批量打分服务（MLX），接口兼容 llama.cpp / Jina 的 /rerank。

设计要点
--------
1. 一次请求里的所有 (query, document) 对拼成一个 batch 前向，GPU 利用率远高于逐条打分。
2. 右侧 padding + causal attention：每条序列的真实 token 看不到后面的 pad，
   所以取「最后一个真实 token」位置的 hidden state 即可。
3. 打分不算词表维度的 lm_head，只用最后的 hidden state 和 (w_yes - w_no) 做点积。
   softmax([no, yes])[1] 与 sigmoid(logit_yes - logit_no) 在数学上完全等价，
   但少一次 15 万维矩阵乘，而且可以把计算放在 fp32 上，
   避免 bf16 logits 把分数压成 1/256 的台阶（会导致大量候选同分）。
4. MLX 的 stream 是线程局部的，初始化阶段算出来的数组必须先 mx.eval 物化，
   否则在 HTTP 请求线程里使用会报 "There is no Stream(gpu, 1) in current thread"。
5. 单请求的内存必须有上界，否则一次几百条长文档的请求就能吃掉几十 GB：
   - 先按长度排序，再按 token/条数预算切子批，逐个前向；
   - MLX 的 free cache 默认等于设备内存（本机 243 GiB），峰值会被永久占住，
     所以启动时显式 set_cache_limit。
   实测单批 7.6 万 token 的峰值约 3.3 GiB，约合 40 MB / 千 token。

环境变量
--------
RERANK_MODEL        模型目录或 HF 仓库名，默认 Qwen/Qwen3-Reranker-0.6B
RERANK_PORT         监听端口，默认 18084
RERANK_HOST         监听地址，默认 0.0.0.0
RERANK_MAX_LEN      单条序列的最大 token 数，默认 8192
RERANK_BATCH_TOKENS 单次前向的 token 上限，默认 32768，超出自动切子批
RERANK_BATCH_DOCS   单次前向的文档条数上限，默认 256
RERANK_CACHE_MB     MLX 空闲缓冲缓存上限（MiB），默认 2048；设 0 则每次分配后立即回收

用法
----
python server_mlx.py
curl -s localhost:18084/rerank -H 'Content-Type: application/json' \
     -d '{"query":"谁负责部署？","documents":["A 负责部署","天气不错"]}'
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
from mlx_lm import load

MODEL = os.environ.get("RERANK_MODEL", "Qwen/Qwen3-Reranker-0.6B")
PORT = int(os.environ.get("RERANK_PORT", "18084"))
HOST = os.environ.get("RERANK_HOST", "0.0.0.0")
MAX_LEN = int(os.environ.get("RERANK_MAX_LEN", "8192"))
BATCH_TOKENS = max(1, int(os.environ.get("RERANK_BATCH_TOKENS", "32768")))
BATCH_DOCS = max(1, int(os.environ.get("RERANK_BATCH_DOCS", "256")))
CACHE_MB = max(0, int(os.environ.get("RERANK_CACHE_MB", "2048")))

# 必须和 GGUF 里的 tokenizer.chat_template.rerank 逐字节一致（结尾那段空的 think 块很关键）。
TMPL = (
    "<|im_start|>system\n"
    'Judge whether the Document meets the requirements based on the Query and the '
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
    "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
    "<Query>: {query}\n"
    "<Document>: {document}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


class Scorer:
    def __init__(self):
        t = time.time()
        # MLX 的 free cache 默认等于设备内存上限（本机 243 GiB），峰值会被永久保留。
        # 这里给它一个确定的上界；注意要在加载权重之前设置，之后不再改动。
        mx.set_cache_limit(CACHE_MB << 20)
        self.model, tokenizer_wrap = load(MODEL)
        self.tok = tokenizer_wrap._tokenizer
        self.lock = threading.Lock()

        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

        # 只保留 yes / no 两个 token 的权重差，跳过整个 lm_head。
        self.inner = self.model.model
        head = self.model.lm_head.weight if getattr(self.model, "lm_head", None) is not None \
            else self.model.model.embed_tokens.weight
        self.wdiff = (head[self.yes].astype(mx.float32) - head[self.no].astype(mx.float32))
        mx.eval(self.wdiff)  # 线程局部 stream，必须物化后才能跨线程使用
        print(f"model loaded in {time.time() - t:.1f}s, yes={self.yes} no={self.no} pad={self.pad}", flush=True)

    def score(self, query, docs):
        seqs = []
        for d in docs:
            text = TMPL.replace("{query}", query).replace("{document}", d)
            seqs.append(self.tok.encode(text, add_special_tokens=False)[:MAX_LEN])

        total = sum(len(s) for s in seqs)
        scores = [0.0] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        batches = 0

        with self.lock:  # 请求级串行：单次 batch 已吃满 GPU，多线程只会互相抢
            mx.reset_peak_memory()
            i = 0
            while i < len(order):
                # 按长度排序后贪心装批：短文档不会被同批的长文档 padding 拖累，
                # 同时保证单批 token 数和条数都不超过预算。
                j, tokens = i, 0
                while j < len(order) and j - i < BATCH_DOCS:
                    n = len(seqs[order[j]])
                    if j > i and tokens + n > BATCH_TOKENS:
                        break
                    tokens += n
                    j += 1
                idx = order[i:j]
                width = max(len(seqs[k]) for k in idx)
                batch = [seqs[k] + [self.pad] * (width - len(seqs[k])) for k in idx]
                ids = mx.array(batch, dtype=mx.int32)
                last_idx = mx.array([len(seqs[k]) - 1 for k in idx], dtype=mx.int32)

                hidden = self.inner(ids)  # [B, L, H]
                last = mx.take_along_axis(hidden, last_idx[:, None, None], axis=1)[:, 0, :]
                out = mx.sigmoid(last.astype(mx.float32) @ self.wdiff)
                mx.eval(out)
                for pos, k in enumerate(idx):
                    scores[k] = float(out[pos])
                batches += 1
                i = j

            peak = mx.get_peak_memory()
        print(
            f"rerank docs={len(docs)} tokens={total} batches={batches} "
            f"peak={peak / 2**30:.2f}GiB",
            file=sys.stderr,
            flush=True,
        )
        return scores, total


SCORER = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # 带上耗时，方便看排队
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            self._send(200, {"status": "ok"})
        elif self.path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{"id": MODEL.split("/")[-1], "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/rerank", "/v1/rerank"):
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n))
            query = req.get("query") or req.get("q")
            docs = req.get("documents") or req.get("docs") or []
            top_n_raw = req.get("top_n")
            top_n = len(docs) if top_n_raw is None else max(0, min(int(top_n_raw), len(docs)))
            if not query or not docs:
                return self._send(400, {"error": "query and documents are required"})
            t = time.perf_counter()
            scores, tokens = SCORER.score(query, docs)
            ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_n]
            self._send(200, {
                "results": [{"index": i, "relevance_score": scores[i]} for i in ranked],
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                "latency_ms": round((time.perf_counter() - t) * 1000, 1),
            })
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": str(e)})


def main():
    global SCORER
    SCORER = Scorer()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"listening on {HOST}:{PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
