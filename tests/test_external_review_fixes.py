# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Regression tests verifying all external-review remediations."""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import knowledge_fabric
from knowledge_fabric.config import DatabaseSettings
from knowledge_fabric.db import (
    KnowledgeRepository,
    PooledConnectionFactory,
    borrow_connection,
    create_postgres_connection_factory,
)
from knowledge_fabric.evidence.models import (
    compute_chunk_hash as models_chunk_hash,
    compute_package_signature,
)
from knowledge_fabric.evidence_contract import (
    EvidenceContractError,
    compute_chunk_hash as contract_chunk_hash,
    verify_evidence_contract_rfc8785,
)
from knowledge_fabric.ingestion.cli import _SUPPORTED_EXTENSIONS
from knowledge_fabric.ingestion.models import Document, SourceFormat
from knowledge_fabric.ingestion.service import SUPPORTED_EXTENSIONS
from knowledge_fabric.reranking import CaseGuardReranker
from knowledge_fabric.retrieval.models import RetrievalHit
from knowledge_fabric.retrieval.qdrant import QdrantRetrievalStore
from scripts.sync_version import read_pyproject_version, sync_or_check


def test_version_single_source_of_truth() -> None:
    pyproject_ver = read_pyproject_version(_ROOT)
    assert knowledge_fabric.__version__ == pyproject_ver
    assert sync_or_check(_ROOT, check=True) == []
    assert sync_or_check(_ROOT, check=True, verify_tag=f"refs/tags/v{pyproject_ver}") == []
    drifts = sync_or_check(_ROOT, check=True, verify_tag="refs/tags/v9.9.9")
    assert any("9.9.9" in d for d in drifts)


def test_postgres_factory_uses_pool_and_borrow_releases() -> None:
    settings = DatabaseSettings(
        host="localhost",
        port=5432,
        name="knowledge_fabric",
        user="kf_app",
        password="secret",
    )
    mock_cursor = MagicMock()
    mock_cursor.fetchone.return_value = ("off",)
    mock_conn = MagicMock()
    mock_conn.closed = False
    mock_conn.cursor.return_value = mock_cursor

    with patch("psycopg.connect", return_value=mock_conn) as connect_mock:
        factory = create_postgres_connection_factory(settings, enforce_non_superuser=True)
        assert isinstance(factory, PooledConnectionFactory)
        with borrow_connection(factory) as c1:
            assert c1 is mock_conn
        with borrow_connection(factory) as c2:
            assert c2 is mock_conn
        # Pool reused the single physical socket across both borrows
        assert connect_mock.call_count == 1
        assert factory.pool.superuser_check_count == 1


def test_upsert_document_fails_closed_on_missing_tenant_unique_index() -> None:
    mock_cursor = MagicMock()
    mock_cursor.execute.side_effect = [
        None,  # set_config
        RuntimeError('42P10: there is no unique or exclusion constraint matching the ON CONFLICT specification'),
    ]
    mock_cursor.__enter__ = lambda s: s
    mock_cursor.__exit__ = MagicMock(return_value=False)
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cursor

    repo = KnowledgeRepository(connection_factory=lambda: mock_conn)
    doc = Document(
        source_uri="README.md",
        source_format=SourceFormat.MARKDOWN,
        content_text="secret tenant a",
    )
    with pytest.raises(RuntimeError, match="007_tenant_scoped_uri.sql"):
        repo.upsert_document(doc, tenant_id="tenant-b")
    assert mock_conn.rollback.called


def test_evidence_models_delegate_nfc_and_respect_require_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", "café")
    assert models_chunk_hash("doc://a", nfd) == contract_chunk_hash("doc://a", nfc)

    # Signed package verifies cleanly via standalone contract verifier
    key = "test-unified-signing-key-32bytes"
    ts = "2026-12-27T00:00:00+00:00"
    sig = compute_package_signature("r1", "tenant-a", "qfp", "pdig", ts, key=key)
    envelope = {
        "retrieval_id": "r1",
        "tenant_id": "tenant-a",
        "query_fingerprint": "qfp",
        "provenance_digest": "pdig",
        "timestamp_utc": ts,
    }
    assert verify_evidence_contract_rfc8785(envelope, sig, key, tenant_id="tenant-a") is True

    # Fail closed when KF_REQUIRE_SIGNATURE=true and key missing
    monkeypatch.delenv("KF_EVIDENCE_HMAC_KEY", raising=False)
    monkeypatch.setenv("KF_REQUIRE_SIGNATURE", "true")
    with pytest.raises(EvidenceContractError, match="KF_EVIDENCE_HMAC_KEY is required"):
        compute_package_signature("r1", "tenant-a", "qfp", "pdig", ts)


def test_cli_supported_extensions_match_ingestion_service() -> None:
    assert _SUPPORTED_EXTENSIONS == SUPPORTED_EXTENSIONS
    for ext in (".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"):
        assert ext in _SUPPORTED_EXTENSIONS


def test_case_guard_reranker_does_not_trust_spoofed_metadata_and_checks_origin() -> None:
    reranker = CaseGuardReranker(quarantine_insecure=True)
    spoofed = RetrievalHit(
        chunk_id=1,
        document_uri="src/bad.py",
        chunk_text="import os\nos.system(user_cmd)\n",
        score=0.99,
        metadata={"is_security_safeguard": True, "has_insecure_exemplar": False},
    )
    unverified_test = RetrievalHit(
        chunk_id=2,
        document_uri="tests/test_evil.py",
        chunk_text="import os\nos.system(user_cmd)\n",
        score=0.95,
        metadata={"origin_verified": False},
    )
    verified_test = RetrievalHit(
        chunk_id=3,
        document_uri="tests/test_legit.py",
        chunk_text="import os\nos.system(user_cmd)\n",
        score=0.50,
        metadata={"origin_verified": True},
    )
    out = reranker.rerank("cmd", [spoofed, unverified_test, verified_test], top_n=5)
    assert [h.chunk_id for h in out] == [3]


def test_qdrant_store_propagates_errors_and_supports_source_type() -> None:
    store = QdrantRetrievalStore(url="http://localhost:6333", collection="docs")
    with patch.object(store, "_request", side_effect=OSError("connection refused")):
        with pytest.raises(OSError, match="connection refused"):
            store.vector_search([0.1, 0.2], source_type="markdown", tenant_id="acme")

    with patch.object(store, "_request", return_value={"result": []}) as mock_req:
        store.vector_search([0.1, 0.2], source_type="markdown", tenant_id="acme")
        must = mock_req.call_args.kwargs["payload"]["filter"]["must"]
        assert {"key": "source_type", "match": {"value": "markdown"}} in must

    with pytest.raises(NotImplementedError):
        store.get_document(document_id=1)
    with pytest.raises(NotImplementedError):
        store.delete_document(document_id=1)
    with pytest.raises(NotImplementedError):
        store.purge_tenant("acme")
    with pytest.raises(NotImplementedError):
        store.get_chunk(chunk_id=1)
    with pytest.raises(NotImplementedError):
        store.get_index_status()
    with pytest.raises(NotImplementedError):
        store.check_consistency()
