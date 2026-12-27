# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Evidence provenance calculation and signing for Knowledge Fabric.

Delegates canonicalization and HMAC-SHA256 signing to the single source of truth
in ``knowledge_fabric.evidence_contract`` (RFC 8785, INT-01/02).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Union

from knowledge_fabric.evidence_contract import (
    EvidenceContractError,
    compute_canonical_contract_bytes,
    sign_evidence_contract_rfc8785,
)


class ProvenanceSigningError(EvidenceContractError):
    """Raised when signing key or tenant context is missing during provenance emission."""


def _extract_field(item: Union[Mapping[str, Any], Any], primary: str, fallback: str = "") -> str:
    if isinstance(item, Mapping):
        val = item.get(primary) or (item.get(fallback) if fallback else None)
    else:
        val = getattr(item, primary, None) or (getattr(item, fallback, None) if fallback else None)
    if val is None or not str(val).strip():
        raise ProvenanceSigningError(f"Missing required provenance field: {primary}")
    return str(val)


def compute_canonical_provenance_bytes(
    tenant_id: str, chunks: Sequence[Union[Mapping[str, Any], Any]]
) -> bytes:
    """Emit byte-identical RFC 8785 provenance payload matching intent-fabric consumer."""
    if not tenant_id or not tenant_id.strip():
        raise ProvenanceSigningError("Tenant ID is mandatory for provenance emission.")
    validated_chunks = [
        {
            "chunk_id": _extract_field(c, "chunk_id"),
            "content_hash": _extract_field(c, "content_hash"),
            "source_uri": _extract_field(c, "source_uri", "document_uri"),
        }
        for c in chunks
    ]
    try:
        return compute_canonical_contract_bytes(
            {"tenant_id": tenant_id, "chunks": validated_chunks},
            tenant_id=tenant_id,
        )
    except EvidenceContractError as exc:
        raise ProvenanceSigningError(str(exc)) from exc


def create_provenance_signature(
    chunks: Sequence[Union[Mapping[str, Any], Any]],
    secret_key: str,
    tenant_id: str,
) -> str:
    """Generate mandatory keyed HMAC-SHA256 provenance signature in Knowledge Fabric."""
    if not secret_key or not secret_key.strip():
        raise ProvenanceSigningError(
            "Signing key is mandatory; unkeyed digest fallback is forbidden."
        )
    validated_chunks = [
        {
            "chunk_id": _extract_field(c, "chunk_id"),
            "content_hash": _extract_field(c, "content_hash"),
            "source_uri": _extract_field(c, "source_uri", "document_uri"),
        }
        for c in chunks
    ]
    try:
        return sign_evidence_contract_rfc8785(
            {"tenant_id": tenant_id, "chunks": validated_chunks},
            secret_key=secret_key,
            tenant_id=tenant_id,
        )
    except EvidenceContractError as exc:
        raise ProvenanceSigningError(str(exc)) from exc
