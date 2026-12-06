import asyncio
import uuid

import httpx
import pytest

from src.api.ingestion_progress import IngestionProgressStore
from src.api.main import app


def test_progress_tracks_stages_monotonically_and_finishes():
    store = IngestionProgressStore()
    progress_id = uuid.uuid4().hex

    store.start(progress_id)
    store.update(progress_id, "chunking")
    store.update(progress_id, "recovering_pages")
    progress = store.get(progress_id)

    assert progress is not None
    assert progress.stage == "chunking"
    assert progress.step == 5
    assert progress.total_steps == 10
    assert progress.percent > 10

    store.succeed(progress_id)
    completed = store.get(progress_id)
    assert completed is not None
    assert completed.status == "succeeded"
    assert completed.percent == 100


def test_progress_failure_preserves_percent_and_sets_error_code():
    store = IngestionProgressStore()
    progress_id = uuid.uuid4().hex

    store.start(progress_id)
    store.update(progress_id, "indexing_neo4j")
    store.fail(progress_id, "NEO4J_INDEXING_FAILED")
    progress = store.get(progress_id)

    assert progress is not None
    assert progress.status == "failed"
    assert progress.stage == "indexing_neo4j"
    assert progress.percent < 100
    assert progress.error_code == "NEO4J_INDEXING_FAILED"


def test_progress_endpoint_returns_current_state():
    progress_id = uuid.uuid4().hex
    app.state.ingestion_progress.start(progress_id)
    app.state.ingestion_progress.update(progress_id, "parsing_pdf")

    async def get_progress():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await client.get(f"/ingestion/progress/{progress_id}")
            preflight = await client.options(
                "/ingestion",
                headers={
                    "Origin": "http://127.0.0.1:3000",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": (
                        "content-type,x-ingestion-progress-id"
                    ),
                },
            )
            missing = await client.get("/ingestion/progress/not-a-uuid")
            return response, preflight, missing

    response, preflight, missing = asyncio.run(get_progress())

    assert response.status_code == 200
    assert response.json()["stage"] == "parsing_pdf"
    assert response.json()["step"] == 2
    assert preflight.status_code == 200
    assert "x-ingestion-progress-id" in preflight.headers[
        "access-control-allow-headers"
    ].lower()
    assert missing.status_code == 404


def test_progress_store_rejects_unknown_stages():
    store = IngestionProgressStore()
    progress_id = uuid.uuid4().hex
    store.start(progress_id)

    with pytest.raises(ValueError, match="Unknown ingestion progress stage"):
        store.update(progress_id, "unknown")
