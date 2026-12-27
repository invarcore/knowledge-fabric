#!/usr/bin/env python3
"""Offline retrieval harness for Knowledge Fabric IR metrics.

Evaluates Lexical (term-overlap TF), Char-Ngram Cosine (dense-style local proxy),
and real Hybrid RRF fusion (``knowledge_fabric.fusion.rrf.reciprocal_rank_fusion``)
with ZERO ground-truth leakage into any scoring function.

Note: The included ``benchmark_dataset.json`` is a small synthetic corpus intended
to validate IR metric plumbing and RRF fusion end-to-end without external APIs.
For production evaluation against real embeddings, run ``knowledge-fabric-eval``.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

# Ensure knowledge_fabric is importable
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from knowledge_fabric.fusion.rrf import reciprocal_rank_fusion
from knowledge_fabric.retrieval.models import RetrievalHit

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def dcg_at_k(relevances: list[int], k: int = 10) -> float:
    """Compute Discounted Cumulative Gain at rank k."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(i + 2)
    return dcg


def ndcg_at_k(retrieved_ids: list[str], ground_truth: dict[str, int], k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank k."""
    relevances = [ground_truth.get(doc_id, 0) for doc_id in retrieved_ids]
    actual_dcg = dcg_at_k(relevances, k=k)

    ideal_relevances = sorted(ground_truth.values(), reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevances, k=k)

    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def mrr_at_k(retrieved_ids: list[str], ground_truth: dict[str, int], k: int = 10) -> float:
    """Compute Mean Reciprocal Rank at rank k."""
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if ground_truth.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_ids: list[str], ground_truth: dict[str, int], k: int = 10) -> float:
    """Compute Recall at rank k."""
    relevant_set = {doc_id for doc_id, rel in ground_truth.items() if rel > 0}
    if not relevant_set:
        return 0.0
    retrieved_set = set(retrieved_ids[:k])
    return len(relevant_set & retrieved_set) / len(relevant_set)


def _char_ngram_vector(text: str, n: int = 3) -> dict[str, float]:
    norm = re.sub(r"\s+", " ", text.lower().strip())
    if not norm:
        return {}
    padded = f" {norm} "
    counts = collections.Counter(padded[i : i + n] for i in range(max(1, len(padded) - n + 1)))
    total = math.sqrt(sum(c * c for c in counts.values())) or 1.0
    return {k: v / total for k, v in counts.items()}


def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())


def _bm25_score(query_tokens: list[str], doc_tokens: list[str], avg_len: float, df: dict[str, int], n_docs: int) -> float:
    k1, b = 1.5, 0.75
    doc_len = len(doc_tokens) or 1
    tf_counts = collections.Counter(doc_tokens)
    score = 0.0
    for term in query_tokens:
        tf = tf_counts.get(term, 0)
        if tf == 0:
            continue
        term_df = df.get(term, 0)
        idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
        denom = tf + k1 * (1.0 - b + b * (doc_len / (avg_len or 1.0)))
        score += idf * (tf * (k1 + 1.0)) / denom
    return score


def run_offline_retrieval(
    corpus: list[dict[str, Any]],
    query: dict[str, Any],
) -> dict[str, list[str]]:
    """Run leak-free lexical, char-trigram cosine, and real RRF fusion ranking.

    Ground-truth labels in ``query['relevant_docs']`` are NEVER accessed here.
    """
    query_text = str(query["text"])
    query_tokens = _TOKEN_RE.findall(query_text.lower())
    query_vec = _char_ngram_vector(query_text, n=3)

    doc_tokens_list = [_TOKEN_RE.findall(str(d.get("text", "")).lower()) for d in corpus]
    avg_len = sum(len(t) for t in doc_tokens_list) / max(1, len(corpus))
    df: dict[str, int] = collections.Counter()
    for toks in doc_tokens_list:
        for unique_tok in set(toks):
            df[unique_tok] += 1

    id_to_idx = {str(doc["id"]): idx for idx, doc in enumerate(corpus)}
    idx_to_id = {idx: str(doc["id"]) for idx, doc in enumerate(corpus)}

    lexical_scored: list[tuple[int, float]] = []
    char_scored: list[tuple[int, float]] = []
    for idx, doc in enumerate(corpus):
        lex = _bm25_score(query_tokens, doc_tokens_list[idx], avg_len, df, len(corpus))
        sim = _cosine(query_vec, _char_ngram_vector(str(doc.get("text", "")), n=3))
        lexical_scored.append((idx, lex))
        char_scored.append((idx, sim))

    lexical_scored.sort(key=lambda pair: (-pair[1], idx_to_id[pair[0]]))
    char_scored.sort(key=lambda pair: (-pair[1], idx_to_id[pair[0]]))

    lexical_hits = [
        RetrievalHit(
            chunk_id=idx,
            document_id=idx,
            document_uri=idx_to_id[idx],
            chunk_index=0,
            chunk_text=str(corpus[idx].get("text", "")),
            score=score,
            source="lexical",
        )
        for idx, score in lexical_scored
    ]
    char_hits = [
        RetrievalHit(
            chunk_id=idx,
            document_id=idx,
            document_uri=idx_to_id[idx],
            chunk_index=0,
            chunk_text=str(corpus[idx].get("text", "")),
            score=score,
            source="vector",
        )
        for idx, score in char_scored
    ]

    fused = reciprocal_rank_fusion(lexical_hits=lexical_hits, vector_hits=char_hits, k=60)
    del id_to_idx  # explicit: scoring uses document index and text only

    return {
        "Lexical Only (BM25)": [idx_to_id[h.chunk_id] for h in lexical_hits],
        "Char-3gram Cosine (Proxy)": [idx_to_id[h.chunk_id] for h in char_hits],
        "Hybrid Fusion (RRF k=60)": [idx_to_id[h.hit.chunk_id] for h in fused],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate offline Knowledge Fabric ranking strategies (leak-free)."
    )
    parser.add_argument(
        "--dataset",
        default=str(_REPO_ROOT / "benchmarks" / "benchmark_dataset.json"),
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument("--k", type=int, default=10, help="Evaluation cutoff rank (default: 10).")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    corpus = data["corpus"]
    queries = data["queries"]

    print("\n" + "=" * 78)
    print("  KNOWLEDGE FABRIC: OFFLINE RETRIEVAL HARNESS (LEAK-FREE SYNTHETIC CORPUS)")
    print("=" * 78)
    print(f"Corpus size: {len(corpus)} docs | Queries: {len(queries)} | Cutoff: @{args.k}")
    print("Note: Uses BM25 + char-trigram cosine proxy (no neural embeddings/reranker).")
    print("      For production metrics on your corpus, run: knowledge-fabric-eval\n")

    strategies = [
        "Lexical Only (BM25)",
        "Char-3gram Cosine (Proxy)",
        "Hybrid Fusion (RRF k=60)",
    ]

    metrics: dict[str, dict[str, list[float]]] = {
        s: {"ndcg": [], "mrr": [], "recall": []} for s in strategies
    }

    for query in queries:
        gt = query["relevant_docs"]
        rankings = run_offline_retrieval(corpus, query)
        for s in strategies:
            retrieved = rankings[s]
            metrics[s]["ndcg"].append(ndcg_at_k(retrieved, gt, k=args.k))
            metrics[s]["mrr"].append(mrr_at_k(retrieved, gt, k=args.k))
            metrics[s]["recall"].append(recall_at_k(retrieved, gt, k=args.k))

    print(
        f"{'Retrieval Strategy':<28} | {'NDCG@' + str(args.k):<10} | {'MRR@' + str(args.k):<10} | {'Recall@' + str(args.k):<10} | {'vs Lexical':<10}"
    )
    print("-" * 78)

    baseline_ndcg = sum(metrics["Lexical Only (BM25)"]["ndcg"]) / max(1, len(queries))
    for s in strategies:
        avg_ndcg = sum(metrics[s]["ndcg"]) / max(1, len(queries))
        avg_mrr = sum(metrics[s]["mrr"]) / max(1, len(queries))
        avg_rec = sum(metrics[s]["recall"]) / max(1, len(queries))
        delta_pct = ((avg_ndcg - baseline_ndcg) / baseline_ndcg) * 100 if baseline_ndcg > 0 else 0.0
        delta_str = "baseline" if s == "Lexical Only (BM25)" else f"{delta_pct:+.1f}%"
        print(f"{s:<28} | {avg_ndcg:.4f}     | {avg_mrr:.4f}     | {avg_rec:.4f}      | {delta_str:<10}")

    print("-" * 78)
    print("Zero ground-truth labels were used during scoring.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
