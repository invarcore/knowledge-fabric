# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Knowledge Fabric package root."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
import tomllib

from knowledge_fabric.evidence_contract import (
    EvidenceContractError,
    sign_evidence_contract_rfc8785,
    verify_evidence_contract_rfc8785,
)


def _resolve_version() -> str:
    """Resolve package version from installed metadata or local pyproject.toml."""
    try:
        return _pkg_version("knowledge-fabric")
    except PackageNotFoundError:
        pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if pyproject_path.is_file():
            data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
            ver = data.get("project", {}).get("version")
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
        return "0.0.0+unknown"


__version__ = _resolve_version()

__all__ = [
    "__version__",
    "EvidenceContractError",
    "sign_evidence_contract_rfc8785",
    "verify_evidence_contract_rfc8785",
]
