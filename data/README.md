# data 目录说明

所有文件都是脚本直接产出的原始数据，没有手工润色。

| 文件 | 产生方式 | 内容 |
|---|---|---|
| `requests-50.json` | `bench/gen_dataset.py` | 50 条候选（约 9.7k token）的请求体，用于延迟/吞吐 |
| `parity_cases.json` | 手工整理 | 24 条候选 × 8 个查询，用于排序一致性；已脱敏 |
| `llamacpp-{10,25,50}.json` | `bench_throughput.py --vary` | llama.cpp 单请求延迟（5 次） |
| `mlx-{10,25,50}.json` | `bench_throughput.py --vary` | MLX 单请求延迟（5 次） |
| `llamacpp-c{2,4}.json` | `bench_throughput.py --concurrency` | 并发 2 / 4 时的排队情况 |
| `mlx-c{2,4}.json` | 同上 | 同上 |
| `parity.json` | `bench/parity.py` | 逐查询的 Spearman、top-5 重合、耗时、最大分差 |
| `ablations.json` | `bench/ablations.py` | 模板差异、精度差异的量化结果 |

## 读法

- `p50_s` 是中位数，`per_doc_ms` 是每条候选的平均耗时，`tokens_per_s` 用响应里的 `usage.prompt_tokens` 算。
- `parity.json` 的 `max_abs_diff` 是分数绝对差，`spearman` 才反映排序是否一致；分数接近的条目上绝对差可以到 0.06 而排序不变。
- `ablations.json` 里 `precision_on_similar_docs` 是精度问题的最直观证据：50 条同质候选，naive bf16 只给出 1 个不同分数。
