#!/usr/bin/env python3
# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Synchronize or verify version strings from pyproject.toml across the repo.

Usage:
    python scripts/sync_version.py          # Update all versioned files from pyproject.toml
    python scripts/sync_version.py --check  # Fail (exit 1) if any file has drifted
    python scripts/sync_version.py --check --verify-tag refs/tags/v0.1.4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_pyproject_version(root: Path = REPO_ROOT) -> str:
    pyproject = root / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    ver = str(data["project"]["version"]).strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.]+)?", ver):
        raise ValueError(f"Invalid version in pyproject.toml: {ver!r}")
    return ver


def _sync_server_json(path: Path, ver: str, check: bool) -> list[str]:
    if not path.is_file():
        return []
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    drifts: list[str] = []
    if data.get("version") != ver:
        drifts.append(f"{path.name}: version {data.get('version')!r} != {ver!r}")
        data["version"] = ver
    for idx, pkg in enumerate(data.get("packages", [])):
        if pkg.get("version") != ver:
            drifts.append(f"{path.name}: packages[{idx}].version {pkg.get('version')!r} != {ver!r}")
            pkg["version"] = ver
    if drifts and not check:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return drifts


def _sync_regex_file(path: Path, patterns: list[tuple[re.Pattern[str], str]], label: str, check: bool) -> list[str]:
    if not path.is_file():
        return []
    original = path.read_text(encoding="utf-8")
    updated = original
    drifts: list[str] = []
    for pat, repl in patterns:
        new_text = pat.sub(repl, updated)
        if new_text != updated:
            drifts.append(f"{label}: drifted version reference")
            updated = new_text
    if drifts and not check:
        path.write_text(updated, encoding="utf-8")
    return drifts


def sync_or_check(root: Path = REPO_ROOT, *, check: bool = False, verify_tag: str | None = None) -> list[str]:
    ver = read_pyproject_version(root)
    drifts: list[str] = []

    if verify_tag:
        tag = verify_tag.strip()
        if tag.startswith("refs/tags/"):
            tag = tag[len("refs/tags/") :]
        if tag.startswith("v"):
            tag_ver = tag[1:]
            if tag_ver != ver:
                drifts.append(f"git tag {tag!r} does not match pyproject.toml version {ver!r}")

    drifts.extend(_sync_server_json(root / "server.json", ver, check))

    drifts.extend(
        _sync_regex_file(
            root / "docker-compose.prod.yml",
            [
                (
                    re.compile(r"ghcr\.io/invarcore/knowledge-fabric:(?:\$\{KF_VERSION:-[^}]+\}|v?\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.]+)?)"),
                    f"ghcr.io/invarcore/knowledge-fabric:${{KF_VERSION:-{ver}}}",
                )
            ],
            "docker-compose.prod.yml",
            check,
        )
    )

    drifts.extend(
        _sync_regex_file(
            root / "deploy/helm/knowledge-fabric/Chart.yaml",
            [
                (re.compile(r"(?m)^version:\s*.*$"), f"version: {ver}"),
                (re.compile(r'(?m)^appVersion:\s*.*$'), f'appVersion: "{ver}"'),
            ],
            "deploy/helm/knowledge-fabric/Chart.yaml",
            check,
        )
    )

    drifts.extend(
        _sync_regex_file(
            root / "README.md",
            [
                (
                    re.compile(r"badge/Release-v\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.]+)?-blue\.svg"),
                    f"badge/Release-v{ver}-blue.svg",
                ),
                (
                    re.compile(r"ghcr\.io/invarcore/knowledge-fabric:v?\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.]+)?"),
                    f"ghcr.io/invarcore/knowledge-fabric:{ver}",
                ),
            ],
            "README.md",
            check,
        )
    )

    return drifts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync or check versions against pyproject.toml.")
    parser.add_argument("--check", action="store_true", help="Fail without modifying files if versions drift.")
    parser.add_argument("--verify-tag", default=None, help="Verify git tag (e.g. refs/tags/v0.1.4) matches pyproject.toml.")
    args = parser.parse_args(argv)

    ver = read_pyproject_version(REPO_ROOT)
    drifts = sync_or_check(REPO_ROOT, check=args.check, verify_tag=args.verify_tag)

    if args.check:
        if drifts:
            print(f"[FAIL] Version drift detected (canonical pyproject.toml version: {ver}):", file=sys.stderr)
            for item in drifts:
                print(f"  - {item}", file=sys.stderr)
            print("Run: python scripts/sync_version.py", file=sys.stderr)
            return 1
        print(f"[PASS] All version references match pyproject.toml ({ver}).")
        return 0

    if drifts:
        print(f"[SYNCED] Updated version references to {ver}:")
        for item in drifts:
            print(f"  - {item}")
    else:
        print(f"[OK] All version references already match {ver}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
