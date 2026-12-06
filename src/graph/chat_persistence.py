"""Supabase Postgres persistence for chat metadata and LangGraph checkpoints."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlsplit

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)


def validate_chat_database_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise ValueError("SUPABASE_DATABASE_URL must be a PostgreSQL connection URL for the existing Supabase project")
    if parsed.password and "@" in parsed.password:
        raise ValueError(
            "URL-encode reserved characters in the SUPABASE_DATABASE_URL password; encode @ as %40"
        )
    if parsed.port == 6543:
        raise ValueError(
            "Use the Supabase direct or session-mode database connection, not the transaction pooler on port 6543"
        )
    return value


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    doc_ids: tuple[str, ...]
    created_at: str
    updated_at: str


class ChatStore:
    """Metadata access through a private PostgreSQL pool; messages stay in checkpoints."""

    def __init__(self, pool: Any):
        self._pool = pool

    async def create(self, conversation_id: str, title: str, doc_ids: tuple[str, ...]) -> Conversation:
        return await asyncio.to_thread(
            self._create, conversation_id, title, doc_ids
        )

    def _create(self, conversation_id: str, title: str, doc_ids: tuple[str, ...]) -> Conversation:
        with self._pool.connection() as conn:
            row = conn.execute(
                """INSERT INTO legal_chat.conversations (id, title, document_scope)
                   VALUES (%s::uuid, %s, %s::jsonb)
                   RETURNING id::text AS id, title, document_scope,
                             created_at::text AS created_at, updated_at::text AS updated_at""",
                (conversation_id, title, json.dumps(doc_ids)),
            ).fetchone()
        return _conversation(row)

    async def get(self, conversation_id: str) -> Conversation | None:
        return await asyncio.to_thread(self._get, conversation_id)

    def _get(self, conversation_id: str) -> Conversation | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """SELECT id::text AS id, title, document_scope,
                          created_at::text AS created_at, updated_at::text AS updated_at
                   FROM legal_chat.conversations WHERE id = %s::uuid""",
                (conversation_id,),
            ).fetchone()
        return _conversation(row) if row else None

    async def list(self, limit: int = 100) -> tuple[Conversation, ...]:
        return await asyncio.to_thread(self._list, limit)

    def _list(self, limit: int) -> tuple[Conversation, ...]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT id::text AS id, title, document_scope,
                          created_at::text AS created_at, updated_at::text AS updated_at
                   FROM legal_chat.conversations
                   ORDER BY updated_at DESC, id DESC LIMIT %s""",
                (limit,),
            ).fetchall()
        return tuple(_conversation(row) for row in rows)

    async def rename(self, conversation_id: str, title: str) -> Conversation | None:
        return await asyncio.to_thread(self._rename, conversation_id, title)

    def _rename(self, conversation_id: str, title: str) -> Conversation | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """UPDATE legal_chat.conversations SET title = %s, updated_at = now()
                   WHERE id = %s::uuid
                   RETURNING id::text AS id, title, document_scope,
                             created_at::text AS created_at, updated_at::text AS updated_at""",
                (title, conversation_id),
            ).fetchone()
        return _conversation(row) if row else None

    async def update_scope(self, conversation_id: str, doc_ids: tuple[str, ...]) -> Conversation | None:
        return await asyncio.to_thread(
            self._update_scope, conversation_id, doc_ids
        )

    def _update_scope(self, conversation_id: str, doc_ids: tuple[str, ...]) -> Conversation | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """UPDATE legal_chat.conversations
                   SET document_scope = %s::jsonb, updated_at = now()
                   WHERE id = %s::uuid
                   RETURNING id::text AS id, title, document_scope,
                             created_at::text AS created_at, updated_at::text AS updated_at""",
                (json.dumps(doc_ids), conversation_id),
            ).fetchone()
        return _conversation(row) if row else None

    async def touch(self, conversation_id: str) -> None:
        await asyncio.to_thread(self._touch, conversation_id)

    def _touch(self, conversation_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE legal_chat.conversations SET updated_at = now() WHERE id = %s::uuid",
                (conversation_id,),
            )

    async def delete(self, conversation_id: str) -> bool:
        return await asyncio.to_thread(self._delete, conversation_id)

    def _delete(self, conversation_id: str) -> bool:
        with self._pool.connection() as conn:
            cursor = conn.execute(
                "DELETE FROM legal_chat.conversations WHERE id = %s::uuid", (conversation_id,)
            )
            return cursor.rowcount > 0


class ThreadedPostgresSaver(BaseCheckpointSaver):
    """Expose the sync PostgreSQL checkpointer to async LangGraph on Windows."""

    def __init__(self, saver: Any):
        super().__init__(serde=saver.serde)
        self._saver = saver

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self._saver.get_tuple, config)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self._saver.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(
            self._saver.put_writes, config, writes, task_id, task_path
        )

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        results = await asyncio.to_thread(
            lambda: tuple(
                self._saver.list(
                    config,
                    filter=filter,
                    before=before,
                    limit=limit,
                )
            )
        )
        for result in results:
            yield result

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self._saver.delete_thread, thread_id)


def _conversation(row: Any) -> Conversation:
    scope = row["document_scope"]
    return Conversation(
        id=row["id"], title=row["title"], doc_ids=tuple(scope),
        created_at=row["created_at"], updated_at=row["updated_at"],
    )


@dataclass
class ChatPersistence:
    store: ChatStore
    checkpointer: ThreadedPostgresSaver
    _pool: Any

    async def close(self) -> None:
        await asyncio.to_thread(self._pool.close)


async def open_chat_persistence(database_url: str) -> ChatPersistence:
    """Open the dedicated-schema checkpointer and metadata pool once at startup."""
    validate_chat_database_url(database_url)
    try:
        from psycopg import Connection
        from psycopg.rows import DictRow, dict_row
        from psycopg_pool import ConnectionPool
        from langgraph.checkpoint.postgres import PostgresSaver
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    except ImportError as exc:
        raise RuntimeError(
            "Chat persistence needs langgraph-checkpoint-postgres and psycopg[binary,pool]"
        ) from exc

    connection_options = "-csearch_path=legal_chat,pg_catalog"
    pool: ConnectionPool[Connection[DictRow]] = ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=5,
        kwargs={"row_factory": dict_row, "options": connection_options},
        open=False,
    )
    try:
        await asyncio.to_thread(pool.open, wait=True)
        checkpointer = ThreadedPostgresSaver(
            PostgresSaver(
                pool,
                serde=JsonPlusSerializer(
                    pickle_fallback=False,
                    allowed_msgpack_modules=None,
                ),
            )
        )
        # The project migration provisions all checkpoint tables. Startup only
        # verifies them; it never performs schema changes.
        def schema_is_ready() -> bool:
            with pool.connection() as conn:
                row = conn.execute(
                    "SELECT to_regclass('legal_chat.checkpoints') IS NOT NULL AS ready"
                ).fetchone()
            return bool(row and row["ready"])

        schema_ready = await asyncio.to_thread(schema_is_ready)
        if not schema_ready:
            raise RuntimeError(
                "Chat checkpoint schema is missing; apply Supabase migration 202611160001_document_chat.sql"
            )
        return ChatPersistence(ChatStore(pool), checkpointer, pool)
    except Exception:
        await asyncio.to_thread(pool.close)
        raise
