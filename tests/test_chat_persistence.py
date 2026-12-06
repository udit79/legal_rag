import asyncio
import threading

import pytest

from src.graph.chat_persistence import (
    ChatStore,
    ThreadedPostgresSaver,
    validate_chat_database_url,
)


def test_chat_store_runs_sync_database_work_in_a_thread():
    database_thread_ids = []
    conversation_id = "00000000-0000-0000-0000-000000000001"

    class Result:
        def fetchone(self):
            return {
                "id": conversation_id,
                "title": "Test",
                "document_scope": [],
                "created_at": "created",
                "updated_at": "updated",
            }

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, _query, _params):
            database_thread_ids.append(threading.get_ident())
            return Result()

    class Pool:
        def connection(self):
            return Connection()

    async def create_conversation():
        event_loop_thread_id = threading.get_ident()
        item = await ChatStore(Pool()).create(conversation_id, "Test", ())
        return event_loop_thread_id, item

    event_loop_thread_id, item = asyncio.run(create_conversation())

    assert item.id == conversation_id
    assert database_thread_ids
    assert database_thread_ids[0] != event_loop_thread_id


def test_threaded_checkpoint_saver_dispatches_to_sync_saver():
    database_thread_ids = []

    class SyncSaver:
        serde = None

        def get_tuple(self, _config):
            database_thread_ids.append(threading.get_ident())
            return None

        def list(self, *_args, **_kwargs):
            database_thread_ids.append(threading.get_ident())
            return iter(())

    async def access_checkpointer():
        event_loop_thread_id = threading.get_ident()
        checkpointer = ThreadedPostgresSaver(SyncSaver())
        assert await checkpointer.aget_tuple({"configurable": {"thread_id": "id"}}) is None
        assert [item async for item in checkpointer.alist(None)] == []
        return event_loop_thread_id

    event_loop_thread_id = asyncio.run(access_checkpointer())

    assert len(database_thread_ids) == 2
    assert all(thread_id != event_loop_thread_id for thread_id in database_thread_ids)


def test_chat_database_rejects_transaction_pooler():
    with pytest.raises(ValueError, match="transaction pooler"):
        validate_chat_database_url(
            "postgresql://user:password@pooler.example.test:6543/postgres"
        )


def test_chat_database_rejects_unescaped_at_in_password():
    with pytest.raises(ValueError, match="encode @ as %40"):
        validate_chat_database_url(
            "postgresql://user:pa@ss@db.example.test:5432/postgres"
        )
