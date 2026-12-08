#!/usr/bin/env python3
"""Offline rank-only replay of the saved provisional text/vector candidate lists."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


DEFAULT_CSV = Path(__file__).resolve().parents[1] / "artifacts/evaluation/phase3_ai_silver_per_query_final.csv"
STRATEGIES = ("fulltext", "vector", "hybrid")
METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10", "mrr")


def fuse_ranks(vector: list[str], fulltext: list[str], *, k: int, vector_weight: float = 1.0) -> list[str]:
    scores: dict[str, float] = {}
    for results, weight in ((vector, vector_weight), (fulltext, 1.0)):
        seen: set[str] = set()
        for rank, item in enumerate(results, 1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))[:10]


def score(ranked: list[str], gold: set[str]) -> tuple[float, ...]:
    recalls = tuple(len(gold.intersection(ranked[:k])) / len(gold) for k in (1, 5, 10))
    dcg = sum(1 / math.log2(rank + 1) for rank, item in enumerate(ranked[:10], 1) if item in gold)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), 10) + 1))
    rr = next((1 / rank for rank, item in enumerate(ranked[:10], 1) if item in gold), 0.0)
    return (*recalls, dcg / ideal, rr)


def replay(path: Path) -> dict:
    queries: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            strategy, query_id = row["strategy"], row["query_id"]
            if strategy not in STRATEGIES:
                raise ValueError(f"Unexpected strategy: {strategy}")
            gold = frozenset(json.loads(row["expected_relevant_chunk_ids"]))
            query = queries.setdefault(query_id, {"gold": gold, "answerability": row["answerability"], "ranks": {}})
            if query["gold"] != gold or query["answerability"] != row["answerability"] or strategy in query["ranks"]:
                raise ValueError(f"Inconsistent or repeated query row: {query_id} / {strategy}")
            ranked = json.loads(row["retrieved_chunk_ids_ranked"])
            if not isinstance(ranked, list) or len(ranked) > 10 or len(set(ranked)) != len(ranked):
                raise ValueError(f"Expected a unique top-ten list: {query_id} / {strategy}")
            query["ranks"][strategy] = ranked
    if not queries:
        raise ValueError("No saved query rows")
    measured: dict[str, list[tuple[float, ...]]] = {}
    baseline_matches = 0
    negatives = 0
    for query_id, query in queries.items():
        rank = query["ranks"]
        if set(rank) != set(STRATEGIES):
            raise ValueError(f"Missing strategy for {query_id}")
        equal = fuse_ranks(rank["vector"], rank["fulltext"], k=60)
        baseline_matches += equal == rank["hybrid"]
        if query["answerability"] == "UNANSWERABLE":
            negatives += 1
            continue
        if query["answerability"] != "ANSWERABLE" or not query["gold"]:
            raise ValueError(f"Unexpected label for {query_id}")
        variants = {
            "fulltext_saved": rank["fulltext"], "vector_saved": rank["vector"], "hybrid_saved": rank["hybrid"],
            "rrf_equal_k60": equal, "rrf_equal_k10": fuse_ranks(rank["vector"], rank["fulltext"], k=10),
            "rrf_vector_1_5x": fuse_ranks(rank["vector"], rank["fulltext"], k=60, vector_weight=1.5),
            "rrf_vector_2x": fuse_ranks(rank["vector"], rank["fulltext"], k=60, vector_weight=2),
        }
        for strategy, ranked in variants.items():
            measured.setdefault(strategy, []).append(score(ranked, query["gold"]))
    if not measured:
        raise ValueError("No answerable queries")
    return {
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "answerable": len(queries) - negatives, "unanswerable_not_scored": negatives,
        "equal_rrf_exact_saved_matches": baseline_matches, "total_queries": len(queries),
        "limits": "Saved top-ten text/vector lists only; provisional labels. No live retrieval, generation, abstention or latency measured.",
        "metrics": {strategy: dict(zip(METRICS, (round(mean(values), 6) for values in zip(*rows))))
                    for strategy, rows in measured.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    print(json.dumps(replay(args.csv), indent=2))


if __name__ == "__main__":
    main()
