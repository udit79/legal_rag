"""Offline trace parenting, fallback, cache, and cancellation checks."""
import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from src.api import chat
from src.graph import analysis_tracing
from src.graph.analysis_cache import AnalysisCache
from test_document_analysis import document, FakeClient


@pytest.fixture
def traced_app(monkeypatch, tmp_path):
    import openai
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer('test.analysis')
    monkeypatch.setattr(analysis_tracing, '_TRACER', tracer)
    monkeypatch.setattr(chat, '_TRACER', tracer)
    source = document(('PRIVATE_DOCUMENT_CONTENT_A', 'PRIVATE_DOCUMENT_CONTENT_B'))
    async def ready(*args):
        return ({'doc_id': source.source_sha256, 'ingestion_run_id': source.ingestion_run_id,
                 'chunking_policy_version': source.chunking_policy_version},)
    async def read(ids):
        return (source,)
    state = NS(model=FakeClient())
    monkeypatch.setenv('OPENAI_API_KEY', 'private-test-key')
    monkeypatch.setattr(chat, '_ready', ready)
    monkeypatch.setattr(openai, 'AsyncOpenAI', lambda **kwargs: state.model)
    app = FastAPI()
    app.state.chat_corpus_reader = NS(read=read)
    app.state.analysis_cache = AnalysisCache(tmp_path / 'cache.sqlite3')
    app.include_router(chat.router)
    yield app, exporter, source, state
    provider.shutdown()


def test_stream_trace_parents_and_cache_hit_without_model_spans(traced_app):
    app, exporter, source, _ = traced_app
    payload = {'kind': 'summarization', 'doc_ids': [source.source_sha256]}
    with TestClient(app) as client:
        first = client.post('/analysis', json=payload)
        result = json.loads(first.text.splitlines()[-1])
        spans = exporter.get_finished_spans()
        root = next(span for span in spans if span.name == 'analysis.run')
        assert result['trace_id'] == format(root.context.trace_id, '032x')
        children = [span for span in spans if span.context.trace_id == root.context.trace_id]
        names = {span.name for span in children}
        assert {'analysis.model', 'analysis.review.validate', 'analysis.review.batch',
                'analysis.synthesis.validate', 'analysis.synthesis.batch', 'analysis.cache.read',
                'analysis.cache.write', 'analysis.graph.plan', 'analysis.verify_current'} <= names
        ids = {span.context.span_id for span in children}
        assert all(span.parent.span_id in ids for span in children if span is not root)
        metadata = repr([(span.attributes, span.events, span.status.description) for span in spans])
        assert 'PRIVATE_DOCUMENT_CONTENT' not in metadata and 'private-test-key' not in metadata
        exporter.clear()
        second = client.post('/analysis', json=payload)
        assert json.loads(second.text.splitlines()[-1])['cache']['hit']
        assert not any(span.name == 'analysis.model' for span in exporter.get_finished_spans())


def test_synthesis_fallback_is_traced_and_normal_retry_reuses_reviews(traced_app):
    app, exporter, source, state = traced_app
    state.model = FakeClient('citation')
    payload = {'kind': 'risk_analysis', 'doc_ids': [source.source_sha256]}
    with TestClient(app) as client:
        response = client.post('/analysis', json=payload)
        result = json.loads(response.text.splitlines()[-1])
        assert result['cache'] == {'hit': False, 'stored': False, 'reason': 'synthesis_incomplete'}
        spans = exporter.get_finished_spans()
        invalid = [span for span in spans if span.name == 'analysis.synthesis.validate']
        assert invalid and all(span.status.status_code == StatusCode.ERROR for span in invalid)
        assert all(span.attributes['validation.reason'] == 'unknown_citations' for span in invalid)
        root = next(span for span in spans if span.name == 'analysis.run')
        assert root.attributes['synthesis.fallback'] is True
        state.model = FakeClient()
        retry = client.post('/analysis', json=payload)
        assert json.loads(retry.text.splitlines()[-1])['cache']['stored']
        assert not any(request.get('response_format') for request in state.model.requests)


def test_stream_cancellation_ends_root_and_model_spans(traced_app):
    app, exporter, source, state = traced_app
    async def run():
        started = asyncio.Event()
        class BlockedClient(FakeClient):
            async def create(self, **kwargs):
                started.set()
                await asyncio.Event().wait()
        state.model = BlockedClient()
        response = await chat.analyze_documents(Request({'type': 'http', 'app': app}),
            chat.AnalysisRequest(kind='summarization', doc_ids=[source.source_sha256]))
        stream = response.body_iterator
        assert json.loads(await anext(stream))['stage'] == 'checking_cache'
        assert json.loads(await anext(stream))['stage'] == 'reviewing'
        pending = asyncio.create_task(anext(stream))
        await asyncio.wait_for(started.wait(), timeout=5)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await stream.aclose()
    asyncio.run(run())
    spans = exporter.get_finished_spans()
    root = next(span for span in spans if span.name == 'analysis.run')
    assert root.attributes['analysis.cancelled'] is True
    assert root.status.status_code == StatusCode.ERROR
    assert any(span.name == 'analysis.model' and span.status.status_code == StatusCode.ERROR for span in spans)
