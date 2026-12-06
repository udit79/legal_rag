import asyncio
from types import SimpleNamespace

import pytest

import src.graph.ingestion_indexer as ingestion_indexer
from src.graph.corpus_reader import CorpusReadError


def test_index_reads_supabase_and_bootstraps_schema_once(monkeypatch):
    source_sha256 = "a" * 64
    document = SimpleNamespace(source_sha256=source_sha256)
    read_calls = []
    schema_calls = []
    write_calls = []

    class Reader:
        async def read(self, source_hashes):
            read_calls.append(source_hashes)
            return (document,)

    class Writer:
        async def write(self, db_connection, documents):
            write_calls.append((db_connection, documents))
            return {"nodes_created": 2, "relationships_created": 1}

    async def initialize_schema(db_connection):
        schema_calls.append(db_connection)

    monkeypatch.setattr(ingestion_indexer, "StructuralGraphWriter", Writer)
    monkeypatch.setattr(ingestion_indexer, "initialize_graph_schema", initialize_schema)
    db_connection = object()
    indexer = ingestion_indexer.IngestionGraphIndexer(Reader(), db_connection)

    async def run():
        counts = await indexer.index(source_sha256)
        assert counts == {"nodes_created": 2, "relationships_created": 1}
        await indexer.index(source_sha256)

    asyncio.run(run())

    assert read_calls == [[source_sha256], [source_sha256]]
    assert schema_calls == [db_connection]
    assert write_calls == [(db_connection, (document,)), (db_connection, (document,))]


def test_index_rejects_missing_corpus_document(monkeypatch):
    class Reader:
        async def read(self, _source_hashes):
            return ()

    async def initialize_schema(_db_connection):
        pytest.fail("Schema must not be initialized for an unreadable document")

    monkeypatch.setattr(ingestion_indexer, "initialize_graph_schema", initialize_schema)
    indexer = ingestion_indexer.IngestionGraphIndexer(Reader(), object())

    with pytest.raises(CorpusReadError):
        asyncio.run(indexer.index("b" * 64))
