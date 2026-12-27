"""Tests for evaluation and benchmark ranking metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.evaluate_retrieval import (
    dcg_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    run_offline_retrieval,
)


def test_mrr_at_k_first_hit() -> None:
    ground_truth = {"doc_1": 2, "doc_2": 1}
    assert mrr_at_k(["doc_1", "doc_3", "doc_4"], ground_truth) == 1.0
    assert mrr_at_k(["doc_3", "doc_1", "doc_4"], ground_truth) == 0.5
    assert mrr_at_k(["doc_3", "doc_4", "doc_5"], ground_truth) == 0.0


def test_recall_at_k() -> None:
    ground_truth = {"doc_1": 1, "doc_2": 1, "doc_3": 1}
    assert recall_at_k(["doc_1", "doc_2"], ground_truth, k=2) == pytest.approx(2 / 3)
    assert recall_at_k(["doc_1", "doc_2", "doc_3"], ground_truth, k=5) == 1.0
    assert recall_at_k(["doc_4", "doc_5"], ground_truth, k=2) == 0.0


def test_ndcg_at_k_ideal() -> None:
    ground_truth = {"doc_1": 2, "doc_2": 1}
    perfect = ["doc_1", "doc_2", "doc_3"]
    assert ndcg_at_k(perfect, ground_truth, k=3) == pytest.approx(1.0)

    suboptimal = ["doc_2", "doc_1", "doc_3"]
    score = ndcg_at_k(suboptimal, ground_truth, k=3)
    assert 0.0 < score < 1.0


def test_ndcg_at_k_empty_ground_truth() -> None:
    assert ndcg_at_k(["doc_1"], {}, k=3) == 0.0


def test_offline_retrieval_has_zero_label_leakage() -> None:
    dataset_path = _ROOT / "benchmarks" / "benchmark_dataset.json"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    corpus = data["corpus"]
    query = dict(data["queries"][0])

    # Run with real ground truth vs emptied vs inverted ground truth
    res_real = run_offline_retrieval(corpus, query)
    query_empty = {**query, "relevant_docs": {}}
    res_empty = run_offline_retrieval(corpus, query_empty)
    query_poison = {**query, "relevant_docs": {doc["id"]: 99 for doc in corpus}}
    res_poison = run_offline_retrieval(corpus, query_poison)

    assert res_real == res_empty == res_poison
