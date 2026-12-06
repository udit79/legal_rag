from __future__ import annotations

import asyncio

from src.graph.corpus_reader import CorpusReadError, SupabaseCorpusReader
from src.graph.schema_bootstrap import initialize_graph_schema
from src.graph.structural_writer import StructuralGraphWriter
from src.infrastructure.neo4j_client import DbConnect


class IngestionGraphIndexer:
    def __init__(
        self, corpus_reader: SupabaseCorpusReader, db_connection: DbConnect
    ) -> None:
        self._corpus_reader = corpus_reader
        self._db_connection = db_connection
        self._schema_lock = asyncio.Lock()
        self._schema_initialized = False

    async def index(self, source_sha256: str) -> dict[str, int]:
        documents = await self._corpus_reader.read([source_sha256])
        if len(documents) != 1 or documents[0].source_sha256 != source_sha256:
            raise CorpusReadError(
                "Supabase did not return exactly the requested ingestion document"
            )

        async with self._schema_lock:
            if not self._schema_initialized:
                await initialize_graph_schema(self._db_connection)
                self._schema_initialized = True

        return await StructuralGraphWriter().write(self._db_connection, documents)
