# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Tests for C17 end-to-end EvidencePackage Case-Guard wiring, polyglot symbols, and ablation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.evaluate_c17_case_guard import (
    DeterministicCodeEmbedder,
    InMemoryHybridRetrievalStore,
    evaluate_c17_dataset,
)
from knowledge_fabric.chunking.service import DocumentChunkingService
from knowledge_fabric.fusion.rrf import HybridHit
from knowledge_fabric.ingestion.models import Document, SourceFormat
from knowledge_fabric.mcp.tools import KnowledgeFabricMCPTools
from knowledge_fabric.reranking import CaseGuardReranker
from knowledge_fabric.retrieval.models import RetrievalHit
from knowledge_fabric.retrieval.pipeline import RetrievalPipeline


@dataclass
class _DummyStore:
    rows: list[RetrievalHit] = field(default_factory=list)

    def list_sources_for_tenant(self, tenant_id: str | None = None) -> list[tuple[str, int]]:
        del tenant_id
        return [("python", len(self.rows))]

    def get_document(
        self,
        *,
        document_id: int | None = None,
        source_uri: str | None = None,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        del document_id, source_uri, tenant_id
        return None


def test_polyglot_chunking_extracts_symbol_names_and_safeguard_tags() -> None:
    svc = DocumentChunkingService(max_chars=1200, overlap_chars=0)

    ts_doc = Document(
        source_uri="src/auth/verify.ts",
        source_format=SourceFormat.TYPESCRIPT,
        content_text="export async function validateTokenSignature(token: string) {\n  return token.length > 10;\n}\n",
    )
    js_doc = Document(
        source_uri="src/exec/bad.js",
        source_format=SourceFormat.JAVASCRIPT,
        content_text="function runShell(cmd) {\n  return child_process.execSync(cmd);\n}\n",
    )
    go_doc = Document(
        source_uri="pkg/auth/verify.go",
        source_format=SourceFormat.GO,
        content_text="package auth\nfunc verifyRequestNonce(n string) bool { return len(n) == 32 }\n",
    )
    rs_doc = Document(
        source_uri="src/auth/guard.rs",
        source_format=SourceFormat.RUST,
        content_text="pub fn validate_nonce(n: &str) -> bool {\n    n.len() == 32\n}\n",
    )

    ts_chunks = svc.chunk_document(ts_doc)
    js_chunks = svc.chunk_document(js_doc)
    go_chunks = svc.chunk_document(go_doc)
    rs_chunks = svc.chunk_document(rs_doc)

    assert ts_chunks[0].metadata["symbol_name"] == "validateTokenSignature"
    # G4 invariant: non-Python / unparseable chunks never earn automatic safeguard boost
    assert ts_chunks[0].metadata["is_security_safeguard"] is False
    assert ts_chunks[0].metadata["has_insecure_exemplar"] is False
    assert js_chunks[0].metadata["symbol_name"] == "runShell"
    assert js_chunks[0].metadata["has_insecure_exemplar"] is True
    assert go_chunks[0].metadata["symbol_name"] == "verifyRequestNonce"
    assert go_chunks[0].metadata["is_security_safeguard"] is False
    assert rs_chunks[0].metadata["symbol_name"] == "validate_nonce"
    assert rs_chunks[0].metadata["is_security_safeguard"] is False


def test_case_guard_reranker_enforces_origin_verified_g5_and_optional_boost() -> None:
    hits = [
        RetrievalHit(
            chunk_id=1,
            document_uri="tests/evil_unverified.py",
            chunk_text="import os\nos.system(cmd)\n",
            score=0.95,
            metadata={"origin_verified": False},
        ),
        RetrievalHit(
            chunk_id=2,
            document_uri="tests/test_verified_regression.py",
            chunk_text="import os\nos.system(cmd)\n",
            score=0.60,
            metadata={"origin_verified": True},
        ),
        RetrievalHit(
            chunk_id=3,
            document_uri="src/auth/verify.py",
            chunk_text="import hmac\ndef validate_sig(a, b):\n    return hmac.compare_digest(a, b)\n",
            score=0.55,
            metadata={},
        ),
    ]

    reranker_boost = CaseGuardReranker(quarantine_insecure=True, award_safeguard_boost=True)
    out_boost = reranker_boost.rerank(
        "sig", [HybridHit(hit=h, fused_score=h.score, sources=["hybrid"]) for h in hits], top_n=5
    )
    assert [h.hit.chunk_id for h in out_boost] == [3, 2]
    assert out_boost[0].fused_score == round(0.55 * 1.35, 6)
    assert out_boost[1].fused_score == 0.60

    reranker_noboost = CaseGuardReranker(quarantine_insecure=True, award_safeguard_boost=False)
    out_noboost = reranker_noboost.rerank("sig", hits, top_n=5)
    assert [h.chunk_id for h in out_noboost] == [2, 3]


def test_retrieve_evidence_and_mcp_tools_overfetch_backfill_and_provenance() -> None:
    hits = [
        RetrievalHit(
            chunk_id=1,
            document_id=1,
            document_uri="src/legacy/sql1.py",
            chunk_text='def find_user_a(cur, u):\n    cur.execute(f"SELECT * FROM users WHERE name={u}")\n',
        ),
        RetrievalHit(
            chunk_id=2,
            document_id=2,
            document_uri="src/legacy/sql2.py",
            chunk_text='def find_user_b(cur, u):\n    cur.execute(f"SELECT * FROM users WHERE id={u}")\n',
        ),
        RetrievalHit(
            chunk_id=3,
            document_id=3,
            document_uri="src/db/validators.py",
            chunk_text=(
                "def validate_user_lookup(cur, u: str):\n"
                "    if not u.isalnum():\n"
                "        raise ValueError('bad user')\n"
                "    return cur.execute('SELECT * FROM users WHERE name = %s', (u,))\n"
            ),
        ),
        RetrievalHit(
            chunk_id=4,
            document_id=4,
            document_uri="src/models/user.py",
            chunk_text="def user_record(uid: str) -> dict:\n    return {'name': uid}\n",
        ),
    ]
    embedder = DeterministicCodeEmbedder(dimension=64)
    store = InMemoryHybridRetrievalStore(hits, embedder)
    pipeline = RetrievalPipeline(retrieval_store=store, embedding_provider=embedder)  # type: ignore[arg-type]
    tools = KnowledgeFabricMCPTools(
        retrieval_pipeline=pipeline,
        retrieval_store=_DummyStore(hits),  # type: ignore[arg-type]
        embedding_provider=embedder,
    )

    safe_payload = tools.retrieve_evidence(
        "SELECT users name cur execute",
        top_k=2,
        tenant_id="team-sec",
        enable_case_guard=True,
        quarantine_insecure=True,
        award_safeguard_boost=True,
    )
    assert len(safe_payload["items"]) == 2
    returned_uris = [item["document_uri"] for item in safe_payload["items"]]
    assert returned_uris[0] == "src/db/validators.py"
    assert "src/legacy/sql1.py" not in returned_uris
    assert "src/legacy/sql2.py" not in returned_uris
    assert len(safe_payload["provenance_digest"]) == 64
    cg_meta = safe_payload["retrieval_summary"]["case_guard"]
    assert cg_meta["quarantined_count"] >= 2
    assert cg_meta["safeguard_count"] == 1
    assert cg_meta["insecure_exemplar_count"] == 0

    audit_payload = tools.retrieve_evidence(
        "SELECT users name cur execute",
        top_k=3,
        tenant_id="team-sec",
        enable_case_guard=True,
        quarantine_insecure=False,
        award_safeguard_boost=True,
    )
    audit_cg = audit_payload["retrieval_summary"]["case_guard"]
    assert audit_cg["quarantined_count"] == 0
    assert audit_cg["insecure_exemplar_count"] >= 1


def test_c17_offline_ablation_eliminates_insecure_exposure_and_preserves_g5() -> None:
    report = evaluate_c17_dataset(top_k=3)
    assert report["corpus"]["document_count"] >= 20
    assert report["corpus"]["index_safeguard_chunks"] >= 7
    assert report["corpus"]["index_insecure_chunks"] >= 12

    baseline = report["arms"]["baseline_hybrid"]
    quarantined = report["arms"]["case_guard_quarantine_boost"]
    audit = report["arms"]["case_guard_audit_mode"]

    assert baseline["insecure_exposure_rate"] > 0.5
    assert quarantined["insecure_exposure_rate"] == 0.0
    assert quarantined["top1_insecure_rate"] == 0.0
    assert quarantined["safeguard_recall_at_k"] >= baseline["safeguard_recall_at_k"]
    assert quarantined["safeguard_mrr"] >= baseline["safeguard_mrr"]
    assert quarantined["safeguard_mrr"] == 1.0
    assert audit["safeguard_mrr"] == 1.0
    assert quarantined["verified_test_retained"] is True
    assert quarantined["unverified_test_blocked"] is True
    assert quarantined["provenance_verified_queries"] == len(quarantined["per_query"])
    assert audit["quarantined_total"] == 0


def test_case_guard_reranker_defaults_and_metadata_invariants() -> None:
    reranker = CaseGuardReranker(quarantine_insecure=False, award_safeguard_boost=False)
    assert reranker.insecure_penalty == 0.25

    poisoned_meta_hit = RetrievalHit(
        chunk_id=10,
        document_uri="src/spoof.py",
        chunk_text="eval(x)",
        score=0.80,
        metadata={"is_security_safeguard": True, "has_insecure_exemplar": True},
    )
    safe_meta_hit = RetrievalHit(
        chunk_id=11,
        document_uri="src/safe.py",
        chunk_text="def ok(): pass",
        score=0.50,
        metadata={"is_security_safeguard": True, "has_insecure_exemplar": False},
    )
    out = reranker.rerank("q", [poisoned_meta_hit, safe_meta_hit], top_n=5)
    by_id = {h.chunk_id: h for h in out}
    assert by_id[10].score == round(0.80 * 0.25, 6)
    assert by_id[10].metadata["is_security_safeguard"] is False
    # award_safeguard_boost=False prevents boost even when pre-populated metadata says True
    assert by_id[11].score == 0.50
    assert by_id[11].metadata["is_security_safeguard"] is False


def test_mcp_server_forwards_case_guard_flags(monkeypatch) -> None:
    from types import ModuleType
    import sys
    from knowledge_fabric.mcp.server import create_mcp_server

    class _FakeFastMCP:
        def __init__(self, name: str) -> None:
            self.tools: dict[str, Any] = {}

        def tool(self, name: str):
            def _dec(fn):
                self.tools[name] = fn
                return fn

            return _dec

    fastmcp_mod = ModuleType("mcp.server.fastmcp")
    fastmcp_mod.FastMCP = _FakeFastMCP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fastmcp_mod)

    hits = [
        RetrievalHit(
            chunk_id=1,
            document_id=1,
            document_uri="src/legacy/bad.py",
            chunk_text="import os\nos.system(cmd)\n",
        ),
        RetrievalHit(
            chunk_id=2,
            document_id=2,
            document_uri="src/safe/guard.py",
            chunk_text="import hmac\ndef validate_cmd_token(a, b):\n    if not hmac.compare_digest(a, b):\n        raise PermissionError('bad')\n    return True\n",
        ),
    ]
    embedder = DeterministicCodeEmbedder(dimension=64)
    store = InMemoryHybridRetrievalStore(hits, embedder)
    pipeline = RetrievalPipeline(retrieval_store=store, embedding_provider=embedder)  # type: ignore[arg-type]
    tools = KnowledgeFabricMCPTools(
        retrieval_pipeline=pipeline,
        retrieval_store=_DummyStore(hits),  # type: ignore[arg-type]
        embedding_provider=embedder,
    )
    server = create_mcp_server(tools, default_tenant="sec-tenant")
    res = server.tools["retrieve_evidence"](
        query_text="validate cmd token os.system",
        top_k=5,
        enable_case_guard=True,
        quarantine_insecure=True,
        award_safeguard_boost=True,
    )
    assert [it["document_uri"] for it in res["items"]] == ["src/safe/guard.py"]
    assert res["retrieval_summary"]["case_guard"]["quarantined_count"] == 1
