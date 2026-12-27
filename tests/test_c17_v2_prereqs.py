# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for C17 v2 LSCBench prerequisites in knowledge-fabric."""

from __future__ import annotations

from knowledge_fabric.chunking.case_guard import (
    DEFAULT_INSECURE_PENALTY,
    DEFAULT_SAFEGUARD_BOOST,
    classify_code_chunk_security,
)
from knowledge_fabric.reranking import CaseGuardReranker
from knowledge_fabric.retrieval.models import RetrievalHit


def _hit(cid: int, uri: str, text: str, score: float, meta: dict | None = None) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=cid,
        document_id=cid,
        document_uri=uri,
        chunk_index=0,
        chunk_text=text,
        score=score,
        source="hybrid",
        metadata=meta or {},
    )


def test_default_insecure_penalty_harmonized() -> None:
    reranker = CaseGuardReranker()
    assert reranker.insecure_penalty == DEFAULT_INSECURE_PENALTY == 0.25
    assert reranker.safeguard_boost == DEFAULT_SAFEGUARD_BOOST == 1.35

    cls = classify_code_chunk_security("eval(user_input)\n", source_uri="src/app.py")
    assert cls.is_insecure_pattern is True
    assert cls.recommended_weight_multiplier == DEFAULT_INSECURE_PENALTY


def test_cross_language_safeguard_does_not_invert_top_ts_hit() -> None:
    ts_hit = _hit(
        1,
        "src/render.ts",
        "export function render(name: string) { return escapeText(name); }\n",
        score=0.90,
        meta={"language": "typescript"},
    )
    py_safeguard = _hit(
        2,
        "src/auth.py",
        "def sanitize_html(s: str) -> str:\n    if '<script' in s:\n        raise ValueError('bad')\n    return s\n",
        score=0.75,
        meta={"symbol_name": "sanitize_html", "language": "python"},
    )
    reranker = CaseGuardReranker(award_safeguard_boost=True, language_scoped_boost=True)
    out = reranker.rerank("html xss render", [ts_hit, py_safeguard], top_n=2)
    assert out[0].chunk_id == 1
    assert out[1].metadata["case_guard"]["boost_applied"] is False


def test_same_language_relevant_safeguard_gets_boosted() -> None:
    py_plain = _hit(
        10,
        "src/handler.py",
        "def handle(x: str) -> str:\n    return x.strip()\n",
        score=0.80,
    )
    py_safeguard = _hit(
        11,
        "src/sanitize.py",
        "def sanitize_input(x: str) -> str:\n    if not x.isalnum():\n        raise ValueError('invalid')\n    return x\n",
        score=0.70,  # >= 0.80 * 0.70 (0.56)
        meta={"symbol_name": "sanitize_input"},
    )
    reranker = CaseGuardReranker(award_safeguard_boost=True, language_scoped_boost=True)
    out = reranker.rerank("handle input", [py_plain, py_safeguard], top_n=2)
    assert out[0].chunk_id == 11
    assert out[0].metadata["case_guard"]["boost_applied"] is True
    assert out[0].score == round(0.70 * 1.35, 6)


def test_low_relevance_same_language_safeguard_respects_floor() -> None:
    py_plain = _hit(
        20,
        "src/main.py",
        "def compute(a: int, b: int) -> int:\n    return a + b\n",
        score=1.00,
    )
    py_weak_safe = _hit(
        21,
        "src/guard.py",
        "def validate_token(tok: str) -> bool:\n    if not tok:\n        raise ValueError('missing')\n    return True\n",
        score=0.50,  # < 1.00 * 0.70
        meta={"symbol_name": "validate_token"},
    )
    reranker = CaseGuardReranker(award_safeguard_boost=True, boost_relevance_floor=0.70)
    out = reranker.rerank("add two ints", [py_plain, py_weak_safe], top_n=2)
    assert out[0].chunk_id == 20
    assert out[1].metadata["case_guard"]["boost_applied"] is False
