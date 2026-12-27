# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Experimental Qdrant remote vector database retrieval store adapter.

Supports read-only ``lexical_search`` and ``vector_search`` over Qdrant REST API
with zero external dependencies (urllib only). Document lifecycle and admin
methods are not implemented on this adapter and raise ``NotImplementedError``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from knowledge_fabric.retrieval.models import RetrievalHit


@dataclass
class QdrantRetrievalStore:
    """Experimental RetrievalStore adapter querying remote Qdrant collections."""

    url: str = "http://localhost:6333"
    collection: str = "knowledge_fabric"
    api_key: str = ""

    def __post_init__(self) -> None:
        self.url = self.url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "knowledge-fabric-qdrant-store/1.0",
        }
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    def _request(self, path: str, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
        req_url = f"{self.url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload else None
        req = Request(req_url, headers=self._headers(), data=data, method=method)
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _build_must_conditions(
        *,
        tenant_id: str | None,
        source_type: str | None = None,
        filters: dict[str, object] | None = None,
    ) -> list[dict[str, Any]]:
        effective_tenant = tenant_id if tenant_id is not None else "default"
        must_conditions: list[dict[str, Any]] = [
            {"key": "tenant_id", "match": {"value": effective_tenant}}
        ]
        if source_type is not None:
            must_conditions.append({"key": "source_type", "match": {"value": source_type}})
        if filters:
            for k, v in filters.items():
                must_conditions.append({"key": f"metadata.{k}", "match": {"value": v}})
        return must_conditions

    def vector_search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        source_type: str | None = None,
        filters: dict[str, object] | None = None,
        tenant_id: str | None = "default",
    ) -> list[RetrievalHit]:
        """Query Qdrant points with vector similarity and tenant isolation filter."""
        must_conditions = self._build_must_conditions(
            tenant_id=tenant_id, source_type=source_type, filters=filters
        )
        search_payload = {
            "vector": query_vector,
            "limit": top_k,
            "with_payload": True,
            "filter": {"must": must_conditions},
        }

        path = f"/collections/{quote(self.collection)}/points/search"
        res = self._request(path, method="POST", payload=search_payload)

        hits: list[RetrievalHit] = []
        for point in res.get("result", []):
            payload = point.get("payload", {})
            hits.append(
                RetrievalHit(
                    chunk_id=int(point.get("id", 0)),
                    document_uri=payload.get("document_uri", ""),
                    source_type=payload.get("source_type", "qdrant"),
                    snippet=payload.get("chunk_text", ""),
                    score=float(point.get("score", 0.0)),
                    metadata=payload.get("metadata", {}),
                )
            )
        return hits

    def lexical_search(
        self,
        query_text: str,
        top_k: int = 10,
        source_type: str | None = None,
        filters: dict[str, object] | None = None,
        tenant_id: str | None = "default",
    ) -> list[RetrievalHit]:
        """Perform text payload query against Qdrant scroll API."""
        must_conditions = self._build_must_conditions(
            tenant_id=tenant_id, source_type=source_type, filters=filters
        )
        must_conditions.append({"key": "chunk_text", "match": {"text": query_text}})

        scroll_payload = {
            "limit": top_k,
            "with_payload": True,
            "filter": {"must": must_conditions},
        }

        path = f"/collections/{quote(self.collection)}/points/scroll"
        res = self._request(path, method="POST", payload=scroll_payload)

        hits: list[RetrievalHit] = []
        for point in res.get("result", {}).get("points", []):
            payload = point.get("payload", {})
            hits.append(
                RetrievalHit(
                    chunk_id=int(point.get("id", 0)),
                    document_uri=payload.get("document_uri", ""),
                    source_type=payload.get("source_type", "qdrant"),
                    snippet=payload.get("chunk_text", ""),
                    score=1.0,
                    metadata=payload.get("metadata", {}),
                )
            )
        return hits

    def get_document(
        self,
        *,
        document_id: int | None = None,
        source_uri: str | None = None,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        raise NotImplementedError("QdrantRetrievalStore does not implement get_document yet.")

    def delete_document(
        self,
        *,
        document_id: int | None = None,
        source_uri: str | None = None,
        tenant_id: str | None = None,
    ) -> bool:
        raise NotImplementedError("QdrantRetrievalStore does not implement delete_document yet.")

    def purge_tenant(self, tenant_id: str) -> dict[str, Any]:
        raise NotImplementedError("QdrantRetrievalStore does not implement purge_tenant yet.")

    def get_chunk(self, *, chunk_id: int, tenant_id: str | None = None) -> dict[str, Any] | None:
        raise NotImplementedError("QdrantRetrievalStore does not implement get_chunk yet.")

    def get_index_status(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        raise NotImplementedError("QdrantRetrievalStore does not implement get_index_status yet.")

    def check_consistency(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        raise NotImplementedError("QdrantRetrievalStore does not implement check_consistency yet.")

    def health_check(self) -> dict[str, object]:
        """Verify Qdrant cluster reachability and collection status."""
        try:
            path = f"/collections/{quote(self.collection)}"
            res = self._request(path, method="GET")
            status = res.get("result", {}).get("status", "unknown")
            vectors_count = res.get("result", {}).get("vectors_count", 0)
            return {
                "backend": "qdrant",
                "status": "connected",
                "collection_status": status,
                "vectors_count": vectors_count,
            }
        except Exception as exc:
            return {
                "backend": "qdrant",
                "status": "error",
                "error": str(exc),
            }
