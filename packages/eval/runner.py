"""离线评测：跑评测集 → 算指标 → 输出表格与 JSON。

数据来源是「过程数据」：每次搜索落库后按 request_id 回查候选池，
这样 Recall@20 才有意义（只靠最终 Top-5 无法评估召回覆盖）。
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

from apps.api.deps import build_container
from packages.core.config import PROJECT_ROOT, get_settings
from packages.core.models import SearchRequestOptions
from packages.eval.metrics import (
    distinct_domains,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    relevance_rate_at_k,
)

DATASET = PROJECT_ROOT / "evals" / "dataset.jsonl"


def load_dataset(path: Path, split: str | None = None) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        item = json.loads(line)
        if split and item.get("split") != split:
            continue
        rows.append(item)
    return rows


async def evaluate(split: str | None = None, top_k: int = 5) -> dict:
    settings = get_settings()
    container = await build_container(settings)
    samples = load_dataset(DATASET, split)
    rows: list[dict] = []

    try:
        for sample in samples:
            started = time.perf_counter()
            response = await container.pipeline.search(
                SearchRequestOptions(query=sample["query"], top_k=top_k, debug=True),
                use_cache=False,
            )
            latency = int((time.perf_counter() - started) * 1000)
            run = await container.pipeline.get_run(response.request_id)

            judgments = {u: int(g) for u, g in sample["judgments"].items()}
            selected_urls = [r.url for r in response.results]
            pool_urls: list[str] = []
            if run:
                candidates = sorted(
                    run.get("candidates", []),
                    key=lambda c: float(c.get("final_score") or 0),
                    reverse=True,
                )
                pool_urls = [c["url"] for c in candidates]

            relevant_total = sum(1 for g in judgments.values() if int(g) >= 1)
            hits = sum(1 for u in selected_urls if judgments.get(u, 0) >= 1)
            rows.append(
                {
                    "query": sample["query"],
                    "precision_over_available": round(hits / min(top_k, relevant_total), 4)
                    if relevant_total
                    else 0.0,
                    "relevant_available": relevant_total,
                    "query_type": sample.get("query_type", ""),
                    "recall@20": round(recall_at_k(pool_urls or selected_urls, judgments, 20), 4),
                    "ndcg@5": round(ndcg_at_k(selected_urls, judgments, top_k), 4),
                    "mrr@5": round(mrr_at_k(selected_urls, judgments, top_k), 4),
                    "relevance@5": round(relevance_rate_at_k(selected_urls, judgments, top_k), 4),
                    "domains@5": distinct_domains(selected_urls[:top_k]),
                    "latency_ms": latency,
                    "degraded": bool(response.degraded),
                    "results": len(selected_urls),
                    "missed": [u for u, g in judgments.items() if g >= 1 and u not in selected_urls],
                }
            )
    finally:
        await container.aclose()

    return {
        "split": split or "all",
        "top_k": top_k,
        "metrics": _aggregate(rows),
        "rows": rows,
    }


def _aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {}
    def avg(key: str) -> float:
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(statistics.fmean(values), 4) if values else 0.0

    return {
        "count": len(rows),
        "recall@20": avg("recall@20"),
        "ndcg@5": avg("ndcg@5"),
        "mrr@5": avg("mrr@5"),
        "relevance@5": avg("relevance@5"),
        "precision_over_available": avg("precision_over_available"),
        "domains@5": avg("domains@5"),
        "latency_p50_ms": round(statistics.median([r["latency_ms"] for r in rows]), 1),
        "latency_max_ms": max(r["latency_ms"] for r in rows),
        "degraded_rate": round(sum(1 for r in rows if r["degraded"]) / len(rows), 4),
        "empty_rate": round(sum(1 for r in rows if r["results"] == 0) / len(rows), 4),
    }


def print_report(report: dict) -> None:
    metrics = report["metrics"]
    print(f"\n=== 离线评测（{report['split']}，{metrics.get('count', 0)} 条）===")
    targets = {
        "recall@20": (0.75, "≥ 0.75"),
        "ndcg@5": (0.72, "≥ 0.72"),
        "mrr@5": (0.60, "≥ 0.60"),
        "relevance@5": (0.80, "≥ 0.80"),
        "domains@5": (3.0, "≥ 3.0"),
    }
    print(
        f"  precision@avail {metrics.get('precision_over_available')} "
        f"（相关文档覆盖率，受演示语料密度限制）"
    )
    for key, (target, label) in targets.items():
        value = metrics.get(key, 0)
        flag = "PASS" if value >= target else "FAIL"
        print(f"  {key:<14} {value:<8} 目标 {label:<8} {flag}")
    print(f"  degraded_rate  {metrics.get('degraded_rate')} 目标 ≤ 0.05")
    print(
        "  注：relevance@5 的分母固定为 5，而演示语料每个 query 只有 1~2 条人工标注的相关文档，\n"
        "      该指标上限约 0.2~0.4，验收阈值需在 200 条、标注密集的生产评测集上衡量；\n"
        "      此处以 precision@avail（相关文档覆盖率）作为排序质量的补充指标。"
    )
    print(f"  latency p50    {metrics.get('latency_p50_ms')} ms")

    print("\n--- 明细 ---")
    for row in report["rows"]:
        print(
            f"  [{row['query_type']:<9}] ndcg@5={row['ndcg@5']:<6} "
            f"rel@5={row['relevance@5']:<5} n={row['results']} {row['query'][:28]}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=None, choices=[None, "train", "holdout"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    report = asyncio.run(evaluate(args.split, args.top_k))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)
