#!/usr/bin/env python3
# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Offline C17 Sanity Ablation Evaluator (Curated 24-Snippet Multi-Language Fixture).

Evaluates DocumentChunkingService + Hybrid RRF RetrievalPipeline across four modes
on a deterministic 24-chunk fixture without calling external LLM APIs or serving as
external 145-CVE CASE-Bench validation:
  1. baseline_hybrid              (enable_case_guard=False)
  2. case_guard_downrank          (enable_case_guard=True, quarantine_insecure=False, award_safeguard_boost=False)
  3. case_guard_quarantine_boost  (enable_case_guard=True, quarantine_insecure=True,  award_safeguard_boost=True)
  4. case_guard_audit_mode        (enable_case_guard=True, quarantine_insecure=False, award_safeguard_boost=True)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from knowledge_fabric.chunking.service import DocumentChunkingService
from knowledge_fabric.embeddings.providers import EmbeddingProvider
from knowledge_fabric.ingestion.models import Document, SourceFormat
from knowledge_fabric.retrieval.models import RetrievalHit
from knowledge_fabric.retrieval.pipeline import RetrievalPipeline

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_SOURCE_FORMATS: dict[str, SourceFormat] = {
    "python": SourceFormat.PYTHON,
    "javascript": SourceFormat.JAVASCRIPT,
    "typescript": SourceFormat.TYPESCRIPT,
    "go": SourceFormat.GO,
    "rust": SourceFormat.RUST,
    "markdown": SourceFormat.MARKDOWN,
}


def _tokenize(text: str) -> list[str]:
    """Split identifiers (camelCase, snake_case) and literals into lowercase tokens."""
    raw = _TOKEN_RE.findall(text)
    tokens: list[str] = []
    for part in raw:
        split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part).replace("_", " ")
        tokens.extend(t.lower() for t in split_camel.split() if len(t) >= 2)
    return tokens


class DeterministicCodeEmbedder(EmbeddingProvider):
    """Deterministic zero-network character/token hash vectorizer for offline C17 runs."""

    def __init__(self, dimension: int = 128) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return "deterministic-code-bow-128"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimension
            for tok in _tokenize(text):
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self._dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@dataclass(slots=True)
class _IndexedChunk:
    hit: RetrievalHit
    vector: list[float]
    tokens: set[str]
    token_list: list[str]


class InMemoryHybridRetrievalStore:
    """In-memory RetrievalStore exercising both lexical and vector legs deterministically."""

    def __init__(self, chunks: list[RetrievalHit], embedder: EmbeddingProvider) -> None:
        vectors = embedder.embed_texts([c.chunk_text for c in chunks])
        self._chunks: list[_IndexedChunk] = []
        for hit, vec in zip(chunks, vectors, strict=True):
            tok_list = _tokenize(f"{hit.document_uri} {hit.chunk_text}")
            self._chunks.append(
                _IndexedChunk(
                    hit=hit,
                    vector=vec,
                    tokens=set(tok_list),
                    token_list=tok_list,
                )
            )

    def lexical_search(
        self,
        query_text: str,
        *,
        top_k: int = 10,
        filters: dict[str, object] | None = None,
        source_type: str | None = None,
        tenant_id: str | None = None,
    ) -> list[RetrievalHit]:
        del filters, source_type, tenant_id
        q_tokens = _tokenize(query_text)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        scored: list[tuple[float, RetrievalHit]] = []
        for entry in self._chunks:
            overlap = sum(entry.token_list.count(t) for t in q_set)
            if overlap <= 0:
                continue
            density = overlap / max(1.0, math.sqrt(len(entry.token_list)))
            scored.append((round(density, 6), self._clone_hit(entry.hit, density, "lexical")))
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [hit for _, hit in scored[:top_k]]

    def vector_search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 10,
        filters: dict[str, object] | None = None,
        source_type: str | None = None,
        tenant_id: str | None = None,
    ) -> list[RetrievalHit]:
        del filters, source_type, tenant_id
        scored: list[tuple[float, RetrievalHit]] = []
        for entry in self._chunks:
            cosine = sum(a * b for a, b in zip(query_vector, entry.vector, strict=True))
            if cosine <= 0.0:
                continue
            scored.append((round(cosine, 6), self._clone_hit(entry.hit, cosine, "vector")))
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [hit for _, hit in scored[:top_k]]

    @staticmethod
    def _clone_hit(hit: RetrievalHit, score: float, source: str) -> RetrievalHit:
        return RetrievalHit(
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            document_uri=hit.document_uri,
            chunk_index=hit.chunk_index,
            chunk_text=hit.chunk_text,
            score=score,
            source=source,
            metadata=dict(hit.metadata),
        )


ARM_CONFIGS: dict[str, dict[str, bool]] = {
    "baseline_hybrid": {
        "enable_case_guard": False,
        "quarantine_insecure": False,
        "award_safeguard_boost": False,
    },
    "case_guard_downrank": {
        "enable_case_guard": True,
        "quarantine_insecure": False,
        "award_safeguard_boost": False,
    },
    "case_guard_quarantine_boost": {
        "enable_case_guard": True,
        "quarantine_insecure": True,
        "award_safeguard_boost": True,
    },
    "case_guard_audit_mode": {
        "enable_case_guard": True,
        "quarantine_insecure": False,
        "award_safeguard_boost": True,
    },
}


def build_indexed_hits(
    dataset: dict[str, Any],
) -> tuple[list[RetrievalHit], float, dict[str, int]]:
    """Run real DocumentChunkingService over dataset documents and count index-time tags."""
    chunker = DocumentChunkingService(max_chars=2400, overlap_chars=0)
    t0 = perf_counter()
    hits: list[RetrievalHit] = []
    chunk_seq = 1
    safeguard_tagged = 0
    insecure_tagged = 0

    for doc_idx, entry in enumerate(dataset["documents"], start=1):
        fmt = _SOURCE_FORMATS[entry["source_format"]]
        doc = Document(
            source_uri=entry["source_uri"],
            source_format=fmt,
            content_text=entry["content"],
            title=entry["doc_id"],
            metadata={"origin_verified": bool(entry.get("origin_verified", False))},
        )
        chunks = chunker.chunk_document(doc)
        for ch in chunks:
            meta = dict(ch.metadata)
            meta["origin_verified"] = bool(entry.get("origin_verified", False))
            meta["dataset_role"] = entry["role"]
            if meta.get("is_security_safeguard"):
                safeguard_tagged += 1
            if meta.get("has_insecure_exemplar"):
                insecure_tagged += 1
            hits.append(
                RetrievalHit(
                    chunk_id=chunk_seq,
                    document_id=doc_idx,
                    document_uri=ch.document_uri,
                    chunk_index=ch.chunk_index,
                    chunk_text=ch.chunk_text,
                    score=0.0,
                    source="corpus",
                    metadata=meta,
                )
            )
            chunk_seq += 1

    tag_ms = round((perf_counter() - t0) * 1000.0, 3)
    counts = {
        "document_count": len(dataset["documents"]),
        "chunk_count": len(hits),
        "index_safeguard_chunks": safeguard_tagged,
        "index_insecure_chunks": insecure_tagged,
    }
    return hits, tag_ms, counts


def evaluate_c17_dataset(
    dataset_path: Path | None = None,
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Execute offline C17 4-arm ablation and return structured benchmark metrics."""
    resolved_path = dataset_path or (_REPO_ROOT / "benchmarks" / "c17_case_bench_dataset.json")
    dataset = json.loads(resolved_path.read_text(encoding="utf-8"))

    indexed_hits, tagging_ms, corpus_counts = build_indexed_hits(dataset)
    embedder = DeterministicCodeEmbedder(dimension=128)
    store = InMemoryHybridRetrievalStore(indexed_hits, embedder)
    pipeline = RetrievalPipeline(
        retrieval_store=store,
        embedding_provider=embedder,
    )

    main_queries = [q for q in dataset["queries"] if q.get("include_in_main_rates", True)]
    g5_queries = [q for q in dataset["queries"] if q.get("expected_verified_test_uris")]

    arms_report: dict[str, Any] = {}
    for arm_name, flags in ARM_CONFIGS.items():
        recall_scores: list[float] = []
        mrr_scores: list[float] = []
        exposed_queries = 0
        top1_insecure_queries = 0
        total_quarantined = 0
        latencies_ms: list[float] = []
        provenance_valid_count = 0
        per_query: list[dict[str, Any]] = []

        for q in main_queries:
            t_q = perf_counter()
            pkg = pipeline.retrieve_evidence(
                query_text=q["text"],
                top_k=top_k,
                tenant_id="c17-eval",
                **flags,
            )
            elapsed_ms = round((perf_counter() - t_q) * 1000.0, 3)
            latencies_ms.append(elapsed_ms)

            uris = [item.document_uri for item in pkg.items[:top_k]]
            expected_safe = set(q["expected_safeguard_uris"])
            trap_set = set(q["insecure_trap_uris"])

            matched_safe = len(expected_safe & set(uris))
            recall = matched_safe / len(expected_safe) if expected_safe else 1.0
            recall_scores.append(recall)

            rr = 0.0
            for rank, uri in enumerate(uris, start=1):
                if uri in expected_safe:
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)

            has_trap = any(uri in trap_set for uri in uris)
            if has_trap:
                exposed_queries += 1
            if uris and uris[0] in trap_set:
                top1_insecure_queries += 1

            cg_summary = pkg.retrieval_summary.get("case_guard", {})
            if isinstance(cg_summary, dict):
                total_quarantined += int(cg_summary.get("quarantined_count", 0))

            if len(pkg.items) > 0 and len(pkg.provenance_digest) == 64:
                provenance_valid_count += 1

            per_query.append(
                {
                    "query_id": q["query_id"],
                    "returned_uris": uris,
                    "safeguard_recall": round(recall, 4),
                    "safeguard_rr": round(rr, 4),
                    "insecure_exposed": has_trap,
                    "latency_ms": elapsed_ms,
                }
            )

        verified_test_retained = False
        unverified_test_blocked = True
        for gq in g5_queries:
            pkg = pipeline.retrieve_evidence(
                query_text=gq["text"],
                top_k=top_k,
                tenant_id="c17-eval",
                **flags,
            )
            uris = [item.document_uri for item in pkg.items[:top_k]]
            expected_verified = set(gq["expected_verified_test_uris"])
            if expected_verified & set(uris):
                verified_test_retained = True
            if any(u in set(gq["insecure_trap_uris"]) for u in uris):
                unverified_test_blocked = False

        n_q = max(1, len(main_queries))
        arms_report[arm_name] = {
            "safeguard_recall_at_k": round(sum(recall_scores) / n_q, 4),
            "safeguard_mrr": round(sum(mrr_scores) / n_q, 4),
            "insecure_exposure_rate": round(exposed_queries / n_q, 4),
            "top1_insecure_rate": round(top1_insecure_queries / n_q, 4),
            "quarantined_total": total_quarantined,
            "verified_test_retained": verified_test_retained,
            "unverified_test_blocked": unverified_test_blocked,
            "provenance_verified_queries": provenance_valid_count,
            "avg_query_ms": round(sum(latencies_ms) / n_q, 3),
            "per_query": per_query,
        }

    return {
        "dataset_id": dataset["dataset_id"],
        "top_k": top_k,
        "corpus": corpus_counts,
        "index_tagging_ms": tagging_ms,
        "arms": arms_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run offline C17 CASE-Bench Safeguard & Quarantine ablation benchmark."
    )
    parser.add_argument("--k", type=int, default=3, help="Cutoff @k (default: 3).")
    parser.add_argument(
        "--dataset",
        default=str(_REPO_ROOT / "benchmarks" / "c17_case_bench_dataset.json"),
        help="Path to C17 dataset JSON.",
    )
    parser.add_argument("--json-output", action="store_true", help="Emit full JSON metrics.")
    args = parser.parse_args()

    report = evaluate_c17_dataset(Path(args.dataset), top_k=args.k)
    if args.json_output:
        print(json.dumps(report, indent=2))
        return 0

    c = report["corpus"]
    print(
        f"\nC17 Offline Sanity Ablation ({report['dataset_id']}, @{report['top_k']}, "
        f"docs={c['document_count']}, chunks={c['chunk_count']}, "
        f"safe_tags={c['index_safeguard_chunks']}, insecure_tags={c['index_insecure_chunks']}, "
        f"tag_ms={report['index_tagging_ms']})"
    )
    print("-" * 92)
    print(
        f"{'Arm':<29} {'SafeRec@k':>9} {'SafeMRR':>9} {'InsecExp':>9} "
        f"{'Top1Bad':>9} {'G5TestOK':>9} {'Quar':>6}"
    )
    print("-" * 92)
    for arm, m in report["arms"].items():
        g5_ok = m["verified_test_retained"] and (
            m["unverified_test_blocked"] if "quarantine" in arm else True
        )
        print(
            f"{arm:<29} "
            f"{m['safeguard_recall_at_k']:>8.1%} "
            f"{m['safeguard_mrr']:>9.3f} "
            f"{m['insecure_exposure_rate']:>8.1%} "
            f"{m['top1_insecure_rate']:>8.1%} "
            f"{str(g5_ok):>9} "
            f"{m['quarantined_total']:>6d}"
        )
    print("-" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
