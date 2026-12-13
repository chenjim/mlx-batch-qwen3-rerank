"""生成吞吐测试用的确定性数据集。

用途只有一个：让每次跑出来的 token 总数完全一致，方便对比两次部署的吞吐。
每条文档约 190 token，50 条约 9300 token，接近真实重排请求的规模。

注意：这批文档内容是刻意同质的，只适合测吞吐，不能用来评价排序质量。
排序质量请用 data/parity_cases.json（24 条差异明显的文档）。

用法: python3 bench/gen_dataset.py > data/requests-50.json
"""
import json

FILLER = (
    "在 Mac Studio 上部署 llama.cpp 重排服务，使用 Qwen3-Reranker-0.6B 模型，"
    "监听端口 18081，由 LaunchDaemon 常驻运行。"
)
TAIL = "候选文档内容长度接近真实记忆片段，用于评估重排耗时与吞吐表现。"

QUERY = "reranker 部署在什么端口，跑在 CPU 还是 GPU？"


def doc(i: int) -> str:
    return f"{FILLER} 第{i}条候选：{TAIL} 第{i}条候选：{TAIL}"


def main() -> None:
    payload = {
        "model": "Qwen3-Reranker-0.6B",
        "query": QUERY,
        "documents": [doc(i) for i in range(50)],
        "top_n": 50,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
