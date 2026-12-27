# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Database connection helpers with integrated RLS-safe pooling."""

from __future__ import annotations

from collections.abc import Callable, Generator
import contextlib
import os
from typing import Any

from knowledge_fabric.config import DatabaseSettings
from knowledge_fabric.db.connection_pool import RLSSafeConnectionPool

ConnectionFactory = Callable[[], Any]

# Prohibited superuser usernames that bypass PostgreSQL Row-Level Security (RLS)
PROHIBITED_SUPERUSER_ROLES = frozenset({"postgres", "root", "superuser", "admin"})


class PooledConnectionFactory:
    """Callable connection factory backed by RLSSafeConnectionPool.

    Calling the factory acquires a verified connection from the pool.
    Callers should release connections via ``borrow_connection(factory)``
    or ``factory.release(conn)``.
    """

    def __init__(self, pool: RLSSafeConnectionPool) -> None:
        self._pool = pool

    @property
    def pool(self) -> RLSSafeConnectionPool:
        return self._pool

    def __call__(self) -> Any:
        return self._pool.acquire()

    def release(self, conn: Any) -> None:
        self._pool.release(conn)


@contextlib.contextmanager
def borrow_connection(connection_factory: ConnectionFactory) -> Generator[Any, None, None]:
    """Acquire a connection from a factory and guarantee release/close on exit."""
    conn = connection_factory()
    try:
        yield conn
    finally:
        release_connection(connection_factory, conn)


def release_connection(connection_factory: ConnectionFactory, conn: Any) -> None:
    """Release a pooled connection or close a non-pooled connection safely."""
    if conn is None:
        return
    release_fn = getattr(connection_factory, "release", None)
    if callable(release_fn):
        release_fn(conn)
        return
    close_fn = getattr(conn, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def create_postgres_connection_factory(
    settings: DatabaseSettings,
    *,
    enforce_non_superuser: bool | None = None,
    use_pool: bool = True,
    max_idle: int | None = None,
    max_active: int | None = None,
) -> ConnectionFactory:
    """Create a lazy PostgreSQL connection factory from database settings.

    Restricts PostgreSQL connection roles to least-privilege tenant roles rather
    than superuser to prevent Row-Level Security (RLS) bypass (KF-01).
    When ``use_pool=True`` (default), backs the factory with
    ``RLSSafeConnectionPool`` for single-pass superuser checks and fail-closed
    tenant context scrubbing on return.
    """

    def _resolve_enforce() -> bool:
        if enforce_non_superuser is not None:
            return enforce_non_superuser
        return os.environ.get("KNOWLEDGE_ENFORCE_NON_SUPERUSER", "true").lower() not in (
            "false",
            "0",
            "off",
            "no",
        )

    def _raw_connect() -> Any:
        import psycopg

        should_enforce = _resolve_enforce()
        if should_enforce and settings.user.lower() in PROHIBITED_SUPERUSER_ROLES:
            raise PermissionError(
                f"PostgreSQL connection role '{settings.user}' is a prohibited superuser role. "
                "Knowledge Fabric requires a dedicated least-privilege tenant role (e.g., 'kf_app') "
                "to ensure Row-Level Security (RLS) policies are enforced (KF-01). "
                "Set KNOWLEDGE_ENFORCE_NON_SUPERUSER=false to override for migrations/admin tooling."
            )

        connect_timeout = int(os.environ.get("KNOWLEDGE_DB_CONNECT_TIMEOUT", "2"))
        return psycopg.connect(
            host=settings.host,
            port=settings.port,
            dbname=settings.name,
            user=settings.user,
            password=settings.password,
            connect_timeout=connect_timeout,
            autocommit=False,
        )

    if use_pool:
        resolved_idle = max_idle if max_idle is not None else int(os.environ.get("KNOWLEDGE_DB_POOL_MAX_IDLE", "8"))
        resolved_active = max_active if max_active is not None else int(os.environ.get("KNOWLEDGE_DB_POOL_MAX_ACTIVE", "16"))
        should_enforce_initial = _resolve_enforce()
        pool = RLSSafeConnectionPool(
            raw_connect_fn=_raw_connect,
            max_idle=resolved_idle,
            max_active=resolved_active,
            enforce_non_superuser=should_enforce_initial,
        )
        return PooledConnectionFactory(pool)

    def _connect_unpooled() -> Any:
        should_enforce = _resolve_enforce()
        conn = _raw_connect()
        if should_enforce:
            try:
                with conn.cursor() as cur:
                    cur.execute("SHOW is_superuser")
                    row = cur.fetchone()
                    if row and str(row[0]).lower() in ("on", "true", "1", "yes"):
                        conn.close()
                        raise PermissionError(
                            f"PostgreSQL connection role '{settings.user}' has superuser privileges (is_superuser=on). "
                            "Knowledge Fabric requires a dedicated least-privilege tenant role (e.g., 'kf_app') "
                            "to ensure Row-Level Security (RLS) policies are enforced (KF-01). "
                            "Set KNOWLEDGE_ENFORCE_NON_SUPERUSER=false to override for migrations/admin tooling."
                        )
            except PermissionError:
                raise
            except Exception:
                pass
        return conn

    return _connect_unpooled
