# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Database access and schema bootstrap."""

from knowledge_fabric.db.audit import AuditLogger
from knowledge_fabric.db.connection import (
    PooledConnectionFactory,
    borrow_connection,
    create_postgres_connection_factory,
    release_connection,
)
from knowledge_fabric.db.connection_pool import RLSSafeConnectionPool, SuperuserViolationError
from knowledge_fabric.db.dimension_guard import DimensionMismatchError, check_embedding_dimension
from knowledge_fabric.db.repository import KnowledgeRepository

__all__ = [
    "AuditLogger",
    "DimensionMismatchError",
    "KnowledgeRepository",
    "PooledConnectionFactory",
    "RLSSafeConnectionPool",
    "SuperuserViolationError",
    "borrow_connection",
    "check_embedding_dimension",
    "create_postgres_connection_factory",
    "release_connection",
]
