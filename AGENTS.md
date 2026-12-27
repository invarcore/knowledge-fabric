# AGENTS.md — Knowledge Fabric Contributor & AI Agent Contract

Instructions for humans and AI coding agents making changes in `knowledge-fabric`.
Advisory rules here are paired with deterministic CI gates—always run the listed checks before committing.

## Single Source of Truth: Versioning
- **Canonical version lives ONLY in `pyproject.toml` (`[project].version`).**
- Runtime code must import `knowledge_fabric.__version__` (never hardcode version strings in Python).
- When bumping a version, update `pyproject.toml`, then run:
  ```bash
  python scripts/sync_version.py
  ```
  This syncs `server.json`, `docker-compose.prod.yml`, `deploy/helm/knowledge-fabric/Chart.yaml`, and `README.md`.
- Verify with `python scripts/sync_version.py --check` (enforced in `ci.yml`, `release.yml`, and `publish-mcp.yml`).

## Change-Impact Checklist
When modifying any area below, update the paired files in the same commit:

| Change Area | Also Check / Update |
| :--- | :--- |
| **Version bump** | `pyproject.toml` -> run `scripts/sync_version.py` -> git tag `vX.Y.Z` must match |
| **New file format / code language** | `src/knowledge_fabric/ingestion/service.py` (`_TEXT_EXTENSIONS` / `_BINARY_EXTENSIONS`) AND `src/knowledge_fabric/ingestion/cli.py` (`_SUPPORTED_EXTENSIONS`) |
| **DB schema migration** | Add numbered SQL under `db/schema/`, update `ci.yml` `Apply DB schema` step, update `docs/data-model.md` |
| **RetrievalStore backend** | Must satisfy full `RetrievalStore` protocol (`src/knowledge_fabric/retrieval/store.py`) including `source_type=` filtering and tenant scoping; add protocol contract tests |
| **Evidence signing / provenance** | `src/knowledge_fabric/evidence_contract.py` is the single canonical RFC 8785 source of truth; `evidence/models.py` and `evidence/provenance.py` must delegate to it |
| **Env vars / config / defaults** | `src/knowledge_fabric/config.py`, `config/settings.yaml`, `docker-compose.yml`, `docker-compose.prod.yml`, `README.md`, `SECURITY.md` |
| **MCP tool signature / new tool** | `src/knowledge_fabric/mcp/tools.py`, `src/knowledge_fabric/mcp/server.py`, `README.md` MCP tools table |
| **CASE-Guard security rules** | `src/knowledge_fabric/chunking/case_guard.py` and `CaseGuardReranker` in `src/knowledge_fabric/reranking/__init__.py` (keep G4/G5 defaults aligned) |
| **Docker entrypoint / ports / transport** | `Dockerfile`, `docker-compose.yml`, `docker-compose.prod.yml`, `README.md` quickstart snippets |

## Non-Negotiable Engineering Invariants
1. **No leaked connections:** Every DB acquisition via `connection_factory()` must release/close in a `finally` block (via `knowledge_fabric.db.connection.release_connection` or context manager). Real Postgres factories use `RLSSafeConnectionPool`.
2. **No cross-tenant fallback writes:** Never rewrite `tenant_id` on `ON CONFLICT` or fall back to unscoped `UNIQUE(source_uri)`. Fail closed if migrations are missing.
3. **No fake/mock data on default production paths:** Sample/demo fixtures belong behind explicit `--demo` flags or under `examples/`—never as the default `Dockerfile` entrypoint or returning fake `"connected"` / latency / scores.
4. **No label leakage in benchmarks:** Scripts under `benchmarks/` must never read ground-truth labels inside scoring functions. If a benchmark is synthetic or illustrative, say so clearly and keep it runnable in CI.
5. **Truthful docs:** Do not advertise uninstalled packages, unpublished registries, or non-conformant backends as production-ready. Label experimental or external-package features explicitly.

## Required Pre-Commit Verification
```bash
python scripts/sync_version.py --check
python scripts/verify_readme_claims.py --offline
ruff check src/ scripts/ benchmarks/
pytest tests/ -q --tb=short --cov=knowledge_fabric --cov-fail-under=90
```
