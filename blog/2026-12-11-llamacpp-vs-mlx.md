# 把重排从 0.8 秒压到 0.11 秒：Qwen3-Reranker 的两种部署方式与三个坑

[TOC]


> 测试机：Mac Studio（Apple M5 Ultra，256 GB 统一内存，macOS 27.2.1）  
> 模型：Qwen3-Reranker-0.6B  
> 代码与原始数据：[chenjim/mlx-batch-qwen3-rerank](https://github.com/chenjim/mlx-batch-qwen3-rerank) 的 `bench/`、`data/`  
> 本文首发地址 <https://h89.cn/archives/916.html>

![Qwen3-Reranker 重排：逐条打分 vs 批量前向](https://blog-chenjim.oss-cn-shanghai.aliyuncs.com/2026/261213-rerank-batch-vs-serial.png-blog?v=131329)

## 一、问题：重排成了 RAG 的延迟大头

检索链路是"粗召 40–50 条 → 重排取前 8"。前面的向量检索是毫秒级，重排却要 **0.8–1 秒**，占了整条链路的大半。

线上用的是 llama.cpp：

```bash
llama-server -m qwen3-reranker-0.6b-q8_0.gguf --rerank --pooling rank \
  -c 32768 -b 8192 -ub 8192 -np 4 --port 18081
```

先做了一轮测量，确认瓶颈在哪：

- **不是 CPU**。日志里明确写着 `offloaded 29/29 layers to GPU`，Qwen3 的 29 层全部在 Metal 上。
- **耗时随总 token 线性**：10 / 25 / 50 条候选（1870 / 4705 / 9430 token）分别是 0.20 / 0.49 / 0.86 秒。
- **并发没有余量**：两个 50 条请求同时到，第二个排队到 1.98 秒，GPU 已经饱和。
- **加槽位没用**：`-np 8` 反而更慢（0.95–1.06 秒），compute buffer 翻倍。
- **网络是另一笔账**：经公网网关绕一圈，再多 0.35–0.4 秒。

算下来 llama.cpp 的有效吞吐约 **12k token/s**，而 `llama-bench` 测同一个模型的 prefill 是 25.7k tok/s @512、21.1k @2048。差了一倍——因为 rerank 是**逐条**打分：50 条候选被拆成 50 次小前向，每次都要重新走一遍权重加载和 kernel 启动，GPU 根本没被喂饱。

这就是改造的切入口：**别逐条打分，一个请求一次前向。**

## 二、两种方案

| | A ｜ llama.cpp | B ｜ MLX 批量 |
|---|---|---|
| 权重 | GGUF Q8_0（610 MB） | HF safetensors bf16（1.1 GB） |
| 执行 | llama.cpp，逐条打分 | mlx-lm，整批一次前向 |
| 并发模型 | `-np 4` 四个槽位 | 单进程串行，一次 batch 吃满 GPU |
| 接口 | `/rerank`、`/v1/rerank` | 同左，可直接替换 |

方案 B 的核心只有三行：

```python
hidden = model.model(ids)                       # [B, L, H]，一次前向
last = take_along_axis(hidden, last_idx, 1)     # 每条序列的最后一个真实 token
scores = sigmoid(last.astype(float32) @ (w_yes - w_no))
```

右侧 padding 配 causal attention，真实 token 不会 attend 到后面的 pad，所以取"最后一个真实 token"的位置就等价于逐条打分。

## 三、同步对比

固定数据集：50 条候选、9730 token。两边用同一个脚本 `bench/bench_throughput.py`，同一台机器，预热 2 次后测 5 次取中位数。

| 候选数 | token | llama.cpp p50 | MLX p50 | 加速 |
|---|---|---|---|---|
| 10 | 1930 | 0.229 s | 0.046 s | 5.0× |
| 25 | 4855 | 0.503 s | 0.059 s | 8.5× |
| 50 | 9730 | **0.805 s** | **0.114 s** | **7.1×** |

![50 条候选延迟对比：llama.cpp 逐条打分 vs MLX 批量前向](https://blog-chenjim.oss-cn-shanghai.aliyuncs.com/2026/261213-rerank-latency-bars.png-blog?v=131337)

有效吞吐从 12.1k tok/s 提到 **85.7k tok/s**。作为参照，同机 `llama-bench` 测这个 GGUF 的 prefill 是 25.7k tok/s @512、21.1k @2048——比批量方案低 3–4 倍。差别不全在"批量"：Q8_0 在 Metal 上要先反量化，而 MLX 直接跑 bf16 原生 kernel，再加上把 50 条候选的 kernel 启动、权重搬运摊到一次前向里。

并发（每个请求都是不同 query，避免缓存干扰）：

| 并发 | llama.cpp 各请求耗时 | MLX 各请求耗时 |
|---|---|---|
| 2 | 1.02 / 1.98 s | 0.115 / 0.220 s |
| 4 | 1.01 / 1.87 / 2.85 / 3.72 s | 0.112 / 0.217 / 0.323 / 0.468 s |

两者都是串行执行（GPU 一次只能跑一个前向），差别在单个请求的绝对成本：MLX 排到第 4 个只要 0.47 秒，llama.cpp 已经 3.7 秒了。

## 四、质量：能不能替换

速度再好，排序变了就不能用。测试集是 24 条主题相近的技术笔记 × 8 个查询，两边对同一批 (query, document) 打分，比较：

- **Spearman 秩相关**：整体排序是否一致
- **top-5 重合**：实际会进 prompt 的那几条是否一致

结果（完整数据在 `data/parity.json`）：

| 指标 | 结果 |
|---|---|
| 平均 Spearman | **0.9967**（最低 0.984） |
| top-5 重合 | **8/8 个查询都是 5/5** |
| 平均耗时 | 583 ms vs 63 ms |

分数绝对值有偏差（最大 0.06），但都出现在本来就接近的条目上，排序没变。偏差来源是 Q8_0 与 bf16 的数值差异，属于可接受范围。

## 五、三个坑

### 坑 1：模板差 19 字节，相关性掉到 0.62

第一版按常见格式手工拼 prompt（system + user + assistant 开头），看起来没问题，分数也能出。但和 GGUF 里的模板逐字节比对后发现，末尾少了一段：

```
<|im_start|>assistant
<think>

</think>

```

Qwen3-Reranker 的模板以一段**空的 think 块**结尾。少了它，模型仍然输出 yes/no 概率，但排序明显漂移。用 `bench/ablations.py` 量化：正确模板 vs 缺 think 块的模板，平均 Spearman **0.617**，最差的一个查询只有 **0.06**——基本等于随机。

正确做法是从 GGUF 里把模板读出来，逐字节对齐：

```python
from gguf import GGUFReader
r = GGUFReader("qwen3-reranker-0.6b-q8_0.gguf")
field = r.fields["tokenizer.chat_template.rerank"]
# 拼成 368 字节的模板，和 HF 侧拼出来的字符串逐字节比较
```

> 教训：reranker 的 prompt 不是"看起来差不多"就行，模板里的空块、结尾换行都会影响打分。

### 坑 2：bf16 直接算分数，50 条候选全同分

修好模板后相关性回到 0.98，但紧接着撞上一个更怪的现象：拿 50 条内容几乎一样的候选去打分，naive 方式最后**只输出 1 个不同的分数**——50 条全并列，和 fp32 算出来的排序相关性直接是 0。

原因在精度。模型输出是 bf16，logits 在 10 这个量级上的间距是 **0.0625**（bf16 只有 8 位尾数）。两个 token 的 logit 差被量化到 1/16 的台阶，softmax 之后分数就落在 1/256 的格点上。候选一多、分数一挤，排序信息全没了。

`bench/ablations.py` 在 50 条同质候选上的对比：

![50 条同质候选：三种实现的分辨力对比](https://blog-chenjim.oss-cn-shanghai.aliyuncs.com/2026/261213-rerank-precision-ablation.png-blog?v=131346)

| 实现 | 不同分数个数（/50） |
|---|---|
| 直接对 bf16 logits 做 softmax | **1** |
| logits 转 fp32 再 softmax | 6 |
| 不算词表维度，fp32 算 yes/no 差 | **50** |

这 50 条候选的真实分数区间只有 3.2×10⁻⁴，用 bf16 logits 完全分辨不出来。

修法是个数学等价变换：

```text
softmax([logit_no, logit_yes])[1]  ≡  sigmoid(logit_yes − logit_no)
```

于是可以跳过整个 15 万维的 `lm_head`，只取最后一个 hidden state 和 `(w_yes − w_no)` 做点积，并且放在 fp32 上算：

```python
wdiff = head[yes].astype(mx.float32) - head[no].astype(mx.float32)
scores = mx.sigmoid(last.astype(mx.float32) @ wdiff)
```

一举两得：**分数恢复分辨力，还省掉一次 15 万维的矩阵乘，更快**。

### 坑 3：MLX 的 stream 是线程局部的

服务用 `ThreadingHTTPServer`，模型在初始化线程加载。第一版把 `wdiff` 算成惰性数组就直接用了，结果请求线程里报：

```text
There is no Stream(gpu, 1) in current thread.
```

MLX 的默认 stream 绑定在线程上，初始化线程里创建的惰性数组跨线程使用时找不到对应的 stream。加一句 `mx.eval(wdiff)` 把数组物化即可。

同样的原因，所有 MLX 计算都放在一把锁里串行执行——单次 batch 已经把 GPU 吃满，多线程只会互相抢，不会有收益。

## 六、需要说明的测量口径

写 benchmark 最怕测出来的不是想测的东西，这几点会影响结论：

1. **llama.cpp 有 prompt 缓存**。同一个请求原地重发，第二次开始几乎不重新 prefill（实测 0.95 → 0.76 秒）。所以脚本默认 `--vary`，每次换一个 query。如果直接拿"重复发同一个请求"的数字，会高估 llama.cpp 约 15%。
2. **合成的同质候选不能评价排序**。`requests-50.json` 里 50 条内容几乎一样，分数挤在 3×10⁻⁴ 区间，任何数值噪声都会改变排名。这种数据集只适合测吞吐，排序质量要用 `parity_cases.json`。
3. **冷启动另算**。llama.cpp 空闲后第一个请求要 1.3 秒，比稳态高 60%。接口测试里如果只发一次，很容易把冷启动当成常态。
4. **网络单独计**。本文所有数字都是本机直连。生产上经公网网关会再多 0.35–0.4 秒，这部分和模型无关，改成本地访问就能省掉。

## 七、结论

- 同一个模型，**逐条打分 vs 批量前向**，差 7 倍。这是调度层面的差别，不是模型层面的。
- 批量前向的质量与 llama.cpp **等价**（Spearman 0.997，top-5 全中），前提是模板逐字节对齐、打分在 fp32 上做。
- 两个坑都很隐蔽：模板少 19 字节、bf16 少 8 位精度，表面只是"模型好像不太行"，并不报错。
- 如果机器不是 Apple Silicon，思路照样成立：PyTorch 里 `tokenizer(padding=True)` + 一次 `model(**batch)` 即可，模板和精度的结论完全通用。

## 八、复现

```bash
# 依赖
python3 -m venv ~/venvs/rerank-mlx && ~/venvs/rerank-mlx/bin/pip install mlx-lm

# 起 MLX 服务
RERANK_PORT=18084 python3 bench/server_mlx.py

# 延迟
python3 bench/bench_throughput.py --url http://127.0.0.1:18084/rerank \
    --requests data/requests-50.json --repeat 5 --vary

# 一致性
python3 bench/parity.py --a http://127.0.0.1:18081/rerank \
    --b http://127.0.0.1:18084/rerank --cases data/parity_cases.json

# 消融
python3 bench/ablations.py --cases data/parity_cases.json --similar data/requests-50.json
```

所有原始结果在 `data/`，跑完的数值应该和本文表格的量级一致；绝对耗时随机器、散热、后台负载会有 5–15% 的浮动。

## 参考来源

1. Qwen3-Reranker-0.6B：模型权重与 rerank chat template（本文模板逐字节对齐的依据）  
   https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
2. llama.cpp：`llama-server --rerank --pooling rank`（逐条打分基准）  
   https://github.com/ggml-org/llama.cpp
3. mlx-lm：Apple Silicon 上的模型加载与批量前向  
   https://github.com/ml-explore/mlx-lm
4. 本仓库：全部基准脚本与原始数据（`bench/`、`data/`）  
   https://github.com/chenjim/mlx-batch-qwen3-rerank

*数据说明：所有耗时为 Mac Studio（M5 Ultra）本机直连、预热 2 次后 5 次取中位数；吞吐用响应里的 `usage.prompt_tokens` 计算。绝对值随散热与后台负载有 5–15% 浮动，量级结论稳定。*