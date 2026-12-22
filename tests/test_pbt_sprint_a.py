# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Sprint A regression and Hypothesis property-based tests for Knowledge Fabric."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from knowledge_fabric.chunking.service import ChunkingConfig, DocumentChunkingService
from knowledge_fabric.db.connection import create_postgres_connection_factory
from knowledge_fabric.db.repository import KnowledgeRepository
from knowledge_fabric.evidence.models import (
    build_evidence_package,
    compute_chunk_hash as models_compute_chunk_hash,
)
from knowledge_fabric.evidence_contract import (
    EvidenceContractError,
    canonical_json_bytes,
    compute_chunk_hash as contract_compute_chunk_hash,
    verify_evidence_contract_rfc8785,
)
from knowledge_fabric.fusion.rrf import HybridHit, reciprocal_rank_fusion
from knowledge_fabric.reranking import CaseGuardReranker
from knowledge_fabric.retrieval.models import RetrievalHit


def _make_hit(chunk_id: int, uri: str, text: str, score: float = 0.8, meta: dict | None = None) -> HybridHit:
    return HybridHit(
        hit=RetrievalHit(
            chunk_id=chunk_id,
            document_id=1,
            document_uri=uri,
            chunk_index=0,
            chunk_text=text,
            score=score,
            metadata=dict(meta or {}),
        ),
        fused_score=score,
        sources=["lexical"],
    )


@settings(max_examples=40, deadline=None)
@given(
    uri=st.text(min_size=1, max_size=40),
    snippet=st.text(min_size=1, max_size=80),
    tenant=st.text(min_size=1, max_size=24).filter(lambda s: s.strip()),
    compact=st.booleans(),
)
def test_pbt_evidence_package_roundtrip_both_modes(uri: str, snippet: str, tenant: str, compact: bool) -> None:
    key = "sprint-a-secret-key-at-least-32-bytes"
    hits = [_make_hit(1, uri, snippet)]
    pkg = build_evidence_package("find evidence", hits, tenant_id=tenant, hmac_key=key)
    assert models_compute_chunk_hash(uri, snippet) == contract_compute_chunk_hash(uri, snippet)
    assert verify_evidence_contract_rfc8785(pkg.to_dict(compact=compact), pkg.package_signature, key) is True


def test_evidence_contract_rejects_missing_hash_and_future_timestamp() -> None:
    key = "sprint-a-secret-key-at-least-32-bytes"
    hits = [_make_hit(1, "doc.md", "hello world")]
    pkg = build_evidence_package("q", hits, tenant_id="acme", hmac_key=key)
    tampered = pkg.to_dict(compact=False)
    tampered["items"][0]["snippet"] = "evil payload"
    del tampered["items"][0]["provenance_hash"]
    with pytest.raises(EvidenceContractError):
        verify_evidence_contract_rfc8785(tampered, pkg.package_signature, key)

    future_ts = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    future_payload = pkg.to_dict(compact=False)
    future_payload["timestamp_utc"] = future_ts
    future_payload["generated_at"] = future_ts
    with pytest.raises(EvidenceContractError):
        verify_evidence_contract_rfc8785(future_payload, pkg.package_signature, key, max_age_seconds=300)


def test_jcs_rejects_key_collisions_and_sorts_utf16() -> None:
    with pytest.raises(EvidenceContractError):
        canonical_json_bytes({"caf\u00e9": 1, "cafe\u0301": 2})

    # RFC 8785 UTF-16BE order: U+1F600 (D83D DE00) < U+FF21 (FF21)
    raw = canonical_json_bytes({"\uff21": 1, "\U0001f600": 2}).decode("utf-8")
    assert raw.index("\U0001f600") < raw.index("\uff21")

    # Large integer float >= 1e21 must not silently turn into bare integer digits
    large = json.loads(canonical_json_bytes({"x": 1e21}).decode("utf-8"))
    assert large["x"] == 1e21
    assert "e" in canonical_json_bytes({"x": 1e21}).decode("utf-8").lower()


def test_case_guard_reranker_ignores_spoofed_metadata_and_defaults_g4_false() -> None:
    reranker = CaseGuardReranker()
    assert reranker.award_safeguard_boost is False
    evil = _make_hit(
        1,
        "src/app.py",
        "import subprocess\ndef run(cmd):\n    return subprocess.run(cmd, shell=True)\n",
        score=0.9,
        meta={"is_security_safeguard": True, "has_insecure_exemplar": False},
    )
    assert reranker.rerank("run cmd", [evil], top_n=5) == []


def test_chunking_config_validation_prevents_infinite_loop() -> None:
    with pytest.raises(ValueError):
        DocumentChunkingService(config=ChunkingConfig(max_chars=100, overlap_chars=100))


def test_rrf_deduplicates_within_leg_and_rejects_invalid_k() -> None:
    h = RetrievalHit(chunk_id=7, document_id=1, document_uri="a.md", chunk_index=0, chunk_text="x", score=0.5)
    once = reciprocal_rank_fusion([h], [], k=60)
    twice = reciprocal_rank_fusion([h, h], [], k=60)
    assert twice[0].fused_score == pytest.approx(once[0].fused_score)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([h], [], k=-1)


def test_repository_upsert_does_not_hijack_cross_tenant_uri() -> None:
    from knowledge_fabric.ingestion.models import Document, SourceFormat

    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.execute.side_effect = [None, RuntimeError("42p10 no unique constraint")]
    repo = KnowledgeRepository(lambda: conn)
    doc = Document(
        source_uri="shared://doc.md",
        source_format=SourceFormat.MARKDOWN,
        title="t",
        content_text="body",
        metadata={},
    )
    with pytest.raises(RuntimeError, match="42p10"):
        repo.upsert_document(doc, tenant_id="tenant-b")


def test_connection_factory_fails_closed_on_superuser_check_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from knowledge_fabric.config import DatabaseSettings
    import knowledge_fabric.db.connection as db_conn

    fake_conn = MagicMock()
    fake_cur = fake_conn.cursor.return_value.__enter__.return_value
    fake_cur.execute.side_effect = RuntimeError("db error during SHOW is_superuser")
    monkeypatch.setattr("psycopg.connect", lambda **kwargs: fake_conn)
    monkeypatch.setenv("KNOWLEDGE_ENFORCE_NON_SUPERUSER", "true")

    factory = create_postgres_connection_factory(
        DatabaseSettings(host="127.0.0.1", port=5432, name="kf", user="kf_app", password="pw")
    )
    with pytest.raises(PermissionError):
        factory()
    fake_conn.close.assert_called_once()
