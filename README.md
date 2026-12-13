# Qwen3-Reranker-0.6B：llama.cpp vs MLX 批量前向

同一个重排模型、同一批请求，两种部署方式的实测对比。所有脚本和原始数据都在仓库里，可以照着复现。

- **A｜llama.cpp**：`llama-server --rerank`，GGUF Q8_0，一次请求里逐条打分。
- **B｜MLX**：`mlx-lm` 加载 bf16 权重，一次请求内所有 (query, document) 对拼成一个 batch，一次前向算完。

测试机：Mac Studio（M5 Ultra，256 GB 统一内存），macOS 27.2.1。

## 结论

50 条候选、9730 token（接近真实 RAG 重排请求的规模）：

| | 单请求 p50 | 每条候选 | 有效吞吐 | 两并发 |
|---|---|---|---|---|
| llama.cpp Q8_0 | 0.805 s | 16.1 ms | 12.1k tok/s | 1.02 / 1.98 s |
| MLX bf16 批量 | **0.114 s** | **2.3 ms** | **85.7k tok/s** | 0.115 / 0.220 s |

**约 7 倍**。四并发时 llama.cpp 墙钟 3.72 s，MLX 0.47 s。

质量上可以替换：24 条候选 × 8 个查询，两种实现的平均 Spearman 秩相关 **0.9967**，top-5 集合 **8/8 个查询完全一致**。分数绝对值最大偏差约 0.06，但都发生在本来就接近的条目上，没有改变排序。

两个容易踩的坑（都有可复现实验）：

1. **prompt 模板差 19 字节，排序相关性掉到 0.617**。Qwen3-Reranker 的 chat template 末尾有一段空的 `<think>` 块，漏掉它分数照样输出，但排序会漂。
2. **bf16 logits 直接算分数，会把候选压成同分**。在 50 条同质候选上，naive 实现只输出 **1 个**不同的分数（50 条全并列），用 fp32 只算 yes/no 两个 token 则输出 50 个。这个坑看起来像"模型不行"，其实是打分算子的精度问题。

## 目录结构

```
bench/
  server_mlx.py        MLX 批量重排服务，接口兼容 /rerank 与 /v1/rerank
  bench_throughput.py  任意 /rerank 服务的延迟/吞吐测试（两边口径一致）
  parity.py            两个服务的排序一致性对比（Spearman、top-k 重合）
  ablations.py         模板与精度两个坑的可复现实验
  gen_dataset.py       生成吞吐测试用的确定性数据集
data/
  requests-50.json     50 条候选、约 9.7k token 的请求体
  parity_cases.json    24 条候选 × 8 个查询的一致性测试集（已脱敏）
  *.json               实测结果，见 data/README.md
deploy/
  local.llama-rerank.plist           launchd 模板（llama.cpp）
  local.mlx-rerank.plist             launchd 模板（MLX）
  local.mlx-rerank.mac-studio.plist  生产部署示例（MLX，指定运行用户）
  install-mac-studio.sh              一键装成 LaunchDaemon（macOS）
blog/
  2026-12-11-llamacpp-vs-mlx.md  完整实测与调试过程
```

## 环境

```
macOS 27.2.1 / Apple M5 Ultra / 256 GB
Python 3.15.3
mlx 0.32.5, mlx-lm 0.32.2, transformers 5.27.0
llama-server 1.1.1 (build 12977, commit 1579b0254)
```

## 快速开始

### 1. 装依赖

```bash
python3 -m venv ~/venvs/rerank-mlx
~/venvs/rerank-mlx/bin/pip install -r requirements.txt
```

模型：`Qwen/Qwen3-Reranker-0.6B`（HF 权重约 1.1 GB）。国内网络可以先设 `HF_ENDPOINT=https://hf-mirror.com`。

### 2. 起两个服务

llama.cpp（逐条打分）：

```bash
llama-server -m qwen3-reranker-0.6b-q8_0.gguf \
  --rerank --pooling rank -c 32768 -b 8192 -ub 8192 -np 4 \
  --host 0.0.0.0 --port 18081 --no-webui
```

MLX（批量前向）：

```bash
RERANK_PORT=18084 python3 bench/server_mlx.py
# 需要自定义模型目录时：RERANK_MODEL=/path/to/qwen3-reranker-0.6b-hf
# 单请求内存上界（都有默认值，一般不用改）：
#   RERANK_BATCH_TOKENS=32768  单次前向的 token 上限，超出自动切子批
#   RERANK_BATCH_DOCS=256      单次前向的文档条数上限
#   RERANK_CACHE_MB=2048       MLX 空闲缓冲缓存上限，设 0 则每次分配后立即回收
```

### 3. 跑基准

```bash
python3 bench/gen_dataset.py > data/requests-50.json   # 已有可跳过

# 延迟 / 吞吐（--vary 每次换 query，避开 llama.cpp 的 prompt 缓存）
python3 bench/bench_throughput.py --url http://127.0.0.1:18081/rerank \
    --requests data/requests-50.json --repeat 5 --vary --label "llama.cpp"

python3 bench/bench_throughput.py --url http://127.0.0.1:18084/rerank \
    --requests data/requests-50.json --repeat 5 --vary --label "mlx"

# 并发（看排队行为）
python3 bench/bench_throughput.py --url http://127.0.0.1:18081/rerank \
    --requests data/requests-50.json --concurrency 4 --vary

# 排序一致性
python3 bench/parity.py --a http://127.0.0.1:18081/rerank \
    --b http://127.0.0.1:18084/rerank --cases data/parity_cases.json
```

### 4. 跑消融实验（只需要 MLX）

```bash
python3 bench/ablations.py --cases data/parity_cases.json \
    --similar data/requests-50.json
```

## 复现时容易踩的四点

1. **llama.cpp 有 prompt 缓存**。同一个请求原地重发，第二次开始几乎不重新 prefill（实测 0.95 s → 0.76 s）。`bench_throughput.py` 加 `--vary` 每次换一个 query，避免把缓存命中当成性能。
2. **合成的同质候选只适合测吞吐**。`requests-50.json` 里 50 条内容几乎一样，分数会挤在一个 3×10⁻⁴ 的区间里，任何数值噪声都会改变排名。评价排序质量请用 `parity_cases.json`。
3. **先预热再计时**。llama.cpp 空闲后的第一个请求要 1.3 s 左右，比稳态高 60%。脚本默认预热 2 次。
4. **一次大请求能把内存吃光**。MLX 的 free cache 默认等于设备内存上限（本机 243 GiB），不设限时单请求峰值（约 40 MB / 千 token）会永久驻留在进程里，最后被系统换出到 swap。本机实测一个 26 万 token 的请求：旧实现事后常驻 12 GB，且随请求规模继续线性增长；现在按 token 预算切子批并把缓存限制在 2 GiB，同一个请求后常驻 3.8 GB、单请求峰值 2.3 GiB，耗时不变，分数与旧实现完全一致（Spearman 1.0、最大分差 0）。

## 适合用哪个

- 已经有 llama.cpp、要求接口稳定、能接受 ~0.8 s：继续用，改成局域网访问就能省 0.3–0.4 s 的网络绕行。
- 延迟敏感、候选数多、机器是 Apple Silicon：批量前向值得改写，收益约 7 倍，排序质量与 llama.cpp 等价。
- 非 Apple 平台：批量前向的思路同样适用（PyTorch 的 `padding` + 一次 forward），本文的模板与精度结论也通用。

## 许可证

代码以 MIT 许可证发布，见 [LICENSE](LICENSE)。

模型权重 `Qwen/Qwen3-Reranker-0.6B` 遵循 Qwen 自身的许可，不在本仓库代码许可范围内。
