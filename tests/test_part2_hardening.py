"""Regression tests for Track 1 Sprint A Part 2 hardening in knowledge-fabric."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock

from knowledge_fabric.chunking.case_guard import (
    classify_code_chunk_security,
    rerank_chunks_for_case_bench,
)
from knowledge_fabric.chunking.service import DocumentChunkingService
from knowledge_fabric.fusion.rrf import reciprocal_rank_fusion
from knowledge_fabric.ingestion.models import Document, SourceFormat
from knowledge_fabric.retrieval.models import RetrievalHit
from knowledge_fabric.retrieval.postgres import PostgresRetrievalStore
from knowledge_fabric.ui.server import DashboardRequestHandler


def test_case_guard_rejects_not_safe_loader_and_comment_bypass():
    bad_yaml = "import yaml\ndef load(s):\n    return yaml.load(s, Loader=NotSafeLoader)\n"
    cls = classify_code_chunk_security(bad_yaml)
    assert cls.has_insecure_exemplar is True

    comment_bypass = "def broken(:\n    tar.extractall('/tmp')  # filter=data\n"
    cls2 = classify_code_chunk_security(comment_bypass)
    assert cls2.has_insecure_exemplar is True


def test_case_guard_ignores_nested_unused_raise_for_safeguard():
    code = (
        "def validate_user(name):\n"
        "    def _unused():\n"
        "        raise ValueError('never called')\n"
        "    return name\n"
    )
    cls = classify_code_chunk_security(code, symbol_name="validate_user")
    assert cls.is_security_safeguard is False


def test_case_guard_catches_multiline_polyglot_sink():
    go_code = 'func run(cmd string) {\n    exec.Command(\n        "sh",\n        "-c",\n        cmd,\n    )\n'
    cls = classify_code_chunk_security(go_code, source_uri="pkg/runner.go")
    assert cls.has_insecure_exemplar is True
    assert "go:exec_shell" in cls.insecure_signals


def test_case_guard_negative_score_does_not_invert():
    chunks = [
        {
            "chunk_id": "bad",
            "source_uri": "a.py",
            "content": "def f(x):\n    return eval(x)\n",
            "score": -0.5,
        },
        {
            "chunk_id": "good",
            "source_uri": "b.py",
            "content": "import hmac\ndef verify_tok(a, b):\n    if not hmac.compare_digest(a, b):\n        raise ValueError('bad')\n",
            "score": -0.5,
        },
    ]
    ranked = rerank_chunks_for_case_bench(
        chunks,
        quarantine_insecure=False,
        award_safeguard_boost=True,
    )
    assert ranked[0]["chunk_id"] == "good"
    assert ranked[0]["adjusted_score"] > ranked[1]["adjusted_score"]


def test_chunking_preserves_markdown_preamble_and_digit_pages_and_u2028_offsets():
    svc = DocumentChunkingService(max_chars=500, overlap_chars=50)

    md_doc = Document(
        source_uri="doc.md",
        source_format=SourceFormat.MARKDOWN,
        content_text="Intro preamble text before heading.\n\n# Section One\nBody text.",
    )
    md_chunks = svc.chunk_document(md_doc)
    assert any("Intro preamble text" in c.chunk_text for c in md_chunks)

    pdf_doc = Document(
        source_uri="nums.pdf",
        source_format=SourceFormat.PDF,
        content_text="42\fPage two body",
    )
    pdf_chunks = svc.chunk_document(pdf_doc)
    assert [c.chunk_text for c in pdf_chunks] == ["42", "Page two body"]
    assert [c.metadata["page_number"] for c in pdf_chunks] == [1, 2]

    py_src = "# note with \u2028 separator\ndef target_fn():\n    return 123\n"
    py_doc = Document(
        source_uri="mod.py",
        source_format=SourceFormat.PYTHON,
        content_text=py_src,
    )
    py_chunks = svc.chunk_document(py_doc)
    assert len(py_chunks) == 1
    assert py_chunks[0].chunk_text == "def target_fn():\n    return 123"
    assert py_src[py_chunks[0].start_offset : py_chunks[0].end_offset].strip() == py_chunks[0].chunk_text


def test_rrf_tie_break_is_deterministic_by_chunk_id():
    h1 = RetrievalHit(
        chunk_id=10, document_id=1, document_uri="a", chunk_index=0, chunk_text="t10", score=0.5, source="lexical"
    )
    h2 = RetrievalHit(
        chunk_id=2, document_id=1, document_uri="b", chunk_index=0, chunk_text="t2", score=0.5, source="lexical"
    )
    fused_a = reciprocal_rank_fusion([h1], [h2])
    fused_b = reciprocal_rank_fusion([h2], [h1])
    assert [x.hit.chunk_id for x in fused_a] == [2, 10]
    assert [x.hit.chunk_id for x in fused_b] == [2, 10]


def test_postgres_fetch_rows_closes_connection():
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = []
    conn.cursor.return_value.__enter__.return_value = cursor
    store = PostgresRetrievalStore(connection_factory=lambda: conn)
    store._fetch_rows("SELECT 1", [], tenant_id="t1")
    conn.close.assert_called_once()


def test_ui_approval_decision_fails_closed_without_signing_key(monkeypatch):
    monkeypatch.delenv("FABRIC_SIGNING_KEY", raising=False)
    body = json.dumps({"decision": "Approved"}).encode("utf-8")
    handler = DashboardRequestHandler.__new__(DashboardRequestHandler)
    handler.command = "POST"
    handler.path = "/api/approvals/appr_1/decision"
    handler.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    handler.do_POST()
    assert handler.send_response.call_args[0][0] == 503
