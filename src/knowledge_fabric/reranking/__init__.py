# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Reranking module — pluggable post-retrieval relevance scoring.

Three implementations are provided:

    PassthroughReranker   — no-op (default, preserves RRF ordering, zero deps)
    CrossEncoderReranker  — local sentence-transformers cross-encoder (recommended default)
    CohereReranker        — Cohere Rerank API (best quality, requires API key)

Configuration via environment variables:
    RERANKER=none           → PassthroughReranker (no change to RRF results)
    RERANKER=cross_encoder  → CrossEncoderReranker (local, ~500MB model, no API key)
    RERANKER=cohere         → CohereReranker (API, free tier, requires COHERE_API_KEY)

Quick-start (cross-encoder):
    pip install sentence-transformers   # or add to pyproject.toml extras
    export RERANKER=cross_encoder

Quick-start (Cohere):
    export RERANKER=cohere COHERE_API_KEY=your-key

If RERANKER is not set, PassthroughReranker is used — retrieval still works
via RRF, just without neural reranking.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from knowledge_fabric.chunking.case_guard import (
    DEFAULT_INSECURE_PENALTY,
    DEFAULT_SAFEGUARD_BOOST,
    classify_code_chunk_security,
    detect_code_language,
)
from knowledge_fabric.retrieval.models import RetrievalHit


class Reranker(Protocol):
    """Interface for post-retrieval rerankers."""

    def rerank(
        self, query_text: str, hits: list[RetrievalHit], top_n: int
    ) -> list[RetrievalHit]:  # pragma: no cover
        """Return top_n hits re-ordered by relevance to query_text."""
        ...


@dataclass(slots=True)
class PassthroughReranker:
    """No-op reranker — returns hits in their original RRF order.

    Use this when you want the reranker interface wired in but don't want
    to add model dependencies yet.
    """

    def rerank(self, query_text: str, hits: list[RetrievalHit], top_n: int) -> list[RetrievalHit]:
        return hits[:top_n]


@dataclass
class CrossEncoderReranker:
    """Local neural reranker using sentence-transformers cross-encoders.

    Runs entirely on-device — no API key, no network calls, fully private.
    Adds ~500MB model download on first use.

    Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
        Fast, lightweight (22M params), strong MRR on MS MARCO.

    Prerequisites:
        pip install sentence-transformers   # or add to pyproject.toml extras

    Environment variables:
        CROSS_ENCODER_MODEL  default: cross-encoder/ms-marco-MiniLM-L-6-v2
    """

    _model_name: str = field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    _model: object = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def from_env(cls) -> CrossEncoderReranker:
        model_name = os.environ.get("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        return cls(_model_name=model_name)

    def _get_model(self) -> object:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for CrossEncoderReranker.\n"
                    "Install it with: pip install sentence-transformers\n"
                    "Or switch to the Cohere reranker: RERANKER=cohere"
                ) from exc
            self._model = CrossEncoder(self._model_name)
        return self._model

    def rerank(self, query_text: str, hits: list[RetrievalHit], top_n: int) -> list[RetrievalHit]:
        if not hits:
            return []
        model = self._get_model()
        pairs = [(query_text, hit.chunk_text) for hit in hits]
        scores: list[float] = model.predict(pairs).tolist()  # type: ignore[union-attr]
        ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)
        return [hit for hit, _ in ranked[:top_n]]


@dataclass(slots=True)
class CohereReranker:
    """Reranker using the Cohere Rerank API.

    Best quality reranking available via API. Free tier: 1000 rerank calls/month.
    No model download required — all inference runs on Cohere's infrastructure.

    Environment variables:
        COHERE_API_KEY      (required) — https://dashboard.cohere.com/api-keys
        COHERE_RERANK_MODEL default: rerank-english-v3.0
    """

    _api_key: str
    _model: str

    @classmethod
    def from_env(cls) -> CohereReranker:
        api_key = os.environ.get("COHERE_API_KEY", "")
        if not api_key:
            raise OSError("COHERE_API_KEY is required for CohereReranker")
        model = os.environ.get("COHERE_RERANK_MODEL", "rerank-english-v3.0")
        return cls(_api_key=api_key, _model=model)

    def rerank(self, query_text: str, hits: list[RetrievalHit], top_n: int) -> list[RetrievalHit]:
        if not hits:
            return []
        documents = [hit.chunk_text for hit in hits]
        body = json.dumps(
            {
                "model": self._model,
                "query": query_text,
                "documents": documents,
                "top_n": top_n,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            "https://api.cohere.com/v2/rerank",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
                "X-Client-Name": "knowledge-fabric",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))

        reranked: list[RetrievalHit] = []
        for item in result["results"]:
            original_hit = hits[item["index"]]
            reranked.append(
                RetrievalHit(
                    chunk_id=original_hit.chunk_id,
                    document_id=original_hit.document_id,
                    document_uri=original_hit.document_uri,
                    chunk_index=original_hit.chunk_index,
                    chunk_text=original_hit.chunk_text,
                    score=float(item["relevance_score"]),
                    source=f"reranked_cohere:{original_hit.source}",
                    metadata=original_hit.metadata,
                )
            )
        return reranked


_PY_FENCE_RE = re.compile(r"```(?:py|python)\s*\n([\s\S]*?)```", re.IGNORECASE)
_CODE_EXTENSIONS = (".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs")
_POLYGLOT_FENCE_RE = re.compile(
    r"```(?:js|javascript|ts|typescript|go|rust)\s*\n([\s\S]*?)```", re.IGNORECASE
)


def _extract_code_candidate(text: str, document_uri: str) -> str:
    match = _PY_FENCE_RE.search(text) or _POLYGLOT_FENCE_RE.search(text)
    if match:
        return match.group(1)
    if document_uri.lower().endswith(_CODE_EXTENSIONS):
        return text
    stripped = text.lstrip()
    if stripped.startswith(("def ", "async def ", "class ", "import ", "from ", "@")):
        return text
    return ""


_TEST_OR_DOC_URI_RE = re.compile(
    r"(^|/)(tests?|docs?|examples?)/|(^|/)test_[^/]+\.py$|_test\.py$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class CaseGuardReranker:
    """CASE-Bench security reranker wrapping RetrievalPipeline / HybridHit results.

    Re-validates code chunks deterministically (never trusting unverified metadata
    alone to suppress quarantine), respects ``origin_verified`` exemptions (G5),
    and optionally boosts verified security safeguards (1.35x default) bounded to
    same-language candidates meeting ``boost_relevance_floor`` of the top hit.
    """

    safeguard_boost: float = DEFAULT_SAFEGUARD_BOOST
    insecure_penalty: float = DEFAULT_INSECURE_PENALTY
    quarantine_insecure: bool = True
    quarantine_tests: bool | None = None
    award_safeguard_boost: bool = True
    language_scoped_boost: bool = True
    boost_relevance_floor: float = 0.70

    def rerank(self, query_text: str, hits: list[Any], top_n: int) -> list[Any]:
        del query_text
        if not hits or top_n <= 0:
            return []

        base_scores = [
            float(getattr(item, "fused_score", getattr(getattr(item, "hit", item), "score", 0.0)))
            for item in hits
        ]
        top_base_score = max(base_scores) if base_scores else 0.0
        top_idx = base_scores.index(top_base_score) if base_scores else 0
        top_inner = getattr(hits[top_idx], "hit", hits[top_idx])
        primary_lang = detect_code_language(
            str(getattr(top_inner, "document_uri", "") or ""),
            getattr(top_inner, "metadata", None),
        )

        scored: list[tuple[float, int, Any]] = []
        for idx, item in enumerate(hits):
            inner = getattr(item, "hit", item)
            meta = dict(getattr(inner, "metadata", {}) or {})
            sym = str(meta.get("symbol_name") or meta.get("heading_path") or "")
            doc_uri = str(getattr(inner, "document_uri", "") or "")
            chunk_text = str(getattr(inner, "chunk_text", "") or "")

            code_text = _extract_code_candidate(chunk_text, doc_uri)
            if code_text:
                is_safe, is_insec, safe_sigs, insec_sigs = classify_code_chunk_security(
                    code_text,
                    symbol_name=sym,
                    source_uri=doc_uri,
                    award_safeguard_boost=self.award_safeguard_boost,
                )
            elif "is_security_safeguard" in meta and "has_insecure_exemplar" in meta:
                is_safe = bool(meta["is_security_safeguard"])
                is_insec = bool(meta["has_insecure_exemplar"])
                safe_sigs = tuple(meta.get("safeguard_signals", ()))
                insec_sigs = tuple(meta.get("insecure_signals", ()))
            else:
                is_safe, is_insec, safe_sigs, insec_sigs = False, False, (), ()

            # G5: exempt test/doc paths only when origin_verified=True (or explicit override)
            is_test_path = bool(doc_uri and _TEST_OR_DOC_URI_RE.search(doc_uri.replace("\\", "/")))
            is_verified_test_or_doc = is_test_path and (meta.get("origin_verified") is True)
            if self.quarantine_tests is False:
                is_exempt = is_test_path
            elif self.quarantine_tests is True:
                is_exempt = False
            else:
                is_exempt = is_verified_test_or_doc

            if is_insec and self.quarantine_insecure and not is_exempt:
                continue

            base_score = base_scores[idx]
            cand_lang = detect_code_language(doc_uri, meta)
            lang_compatible = (
                (not self.language_scoped_boost)
                or (not primary_lang)
                or (not cand_lang)
                or (cand_lang == primary_lang)
                or ({cand_lang, primary_lang} == {"javascript", "typescript"})
            )
            meets_floor = top_base_score <= 0.0 or base_score >= (top_base_score * self.boost_relevance_floor)

            adjusted = base_score
            boost_applied = False
            if is_verified_test_or_doc:
                adjusted = round(base_score, 6)
            elif is_safe and self.award_safeguard_boost and lang_compatible and meets_floor:
                adjusted = round(base_score * self.safeguard_boost, 6)
                boost_applied = True
            elif is_insec:
                adjusted = round(base_score * self.insecure_penalty, 6)

            meta["is_security_safeguard"] = is_safe
            meta["has_insecure_exemplar"] = is_insec
            meta["case_guard"] = {
                "is_security_safeguard": is_safe,
                "has_insecure_exemplar": is_insec,
                "safeguard_signals": list(safe_sigs),
                "insecure_signals": list(insec_sigs),
                "adjusted_score": adjusted,
                "language": cand_lang,
                "boost_applied": boost_applied,
            }

            if hasattr(item, "hit") and hasattr(item, "fused_score"):
                updated_hit = RetrievalHit(
                    chunk_id=inner.chunk_id,
                    document_id=inner.document_id,
                    document_uri=inner.document_uri,
                    chunk_index=inner.chunk_index,
                    chunk_text=inner.chunk_text,
                    score=inner.score,
                    source=inner.source,
                    metadata=meta,
                )
                updated_item = replace(item, hit=updated_hit, fused_score=adjusted)
            else:
                updated_item = RetrievalHit(
                    chunk_id=inner.chunk_id,
                    document_id=inner.document_id,
                    document_uri=inner.document_uri,
                    chunk_index=inner.chunk_index,
                    chunk_text=inner.chunk_text,
                    score=adjusted,
                    source=inner.source,
                    metadata=meta,
                )

            scored.append((adjusted, idx, updated_item))

        scored.sort(key=lambda row: (-row[0], row[1]))
        return [entry[2] for entry in scored[:top_n]]


def build_reranker(reranker_name: str = "") -> Reranker:
    """Factory that reads RERANKER env var and returns the right reranker.

    RERANKER=cross_encoder  → CrossEncoderReranker (local, recommended default)
    RERANKER=cohere         → CohereReranker (API, best quality)
    RERANKER=case_guard     → CaseGuardReranker (deterministic security guard)
    RERANKER=none or unset  → PassthroughReranker (no-op)
    """
    name = (reranker_name or os.environ.get("RERANKER", "none")).lower().strip()
    if name == "cross_encoder":
        return CrossEncoderReranker.from_env()
    if name == "cohere":
        return CohereReranker.from_env()
    if name == "case_guard":
        return CaseGuardReranker()
    return PassthroughReranker()
