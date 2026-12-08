"""Offline regression tests for persistent reuse, invalidation, and graph coverage."""
import asyncio
from dataclasses import replace
import json
import sqlite3
from types import SimpleNamespace as NS

import pytest

from src.graph.analysis_cache import AnalysisCache, analysis_identity
from src.graph.analysis_graph import plans_from_rows, order_fragments
from src.graph.document_analysis import AnalysisError, DocumentAnalyzer, prepare
from test_document_analysis import document, FakeClient


def test_persistent_cache_and_corrupt_entry(tmp_path):
    path = tmp_path / 'cache.sqlite3'
    assert AnalysisCache(path).put('key', {'answer': 'Saved'})
    assert AnalysisCache(path).get('key')['value'] == {'answer': 'Saved'}
    with sqlite3.connect(path) as db:
        db.execute("UPDATE entries SET payload='corrupt' WHERE key='key'")
    assert AnalysisCache(path).get('key') is None


def test_unwritable_cache_is_optional(tmp_path):
    cache = AnalysisCache(tmp_path)  # A directory cannot be opened as a SQLite file.
    assert cache.get('key') is None
    assert cache.put('key', {}) is False


def test_identity_includes_scope_source_provenance_model_prompt_and_plan(monkeypatch):
    from pathlib import Path
    original = document()
    def key(docs=(original,), kind='summarization', model='model-a', plans=None):
        return analysis_identity(docs, kind, model, plans or {}, 'provider')
    initial = key()
    assert initial == key()
    assert initial != key(kind='risk_analysis')
    assert initial != key(model='model-b')
    assert initial != key(plans={'edges': [[0, 1]]})
    assert initial != key(docs=(replace(original, ingestion_run_id='new-run'),))
    changed = replace(original.chunks[0], raw_text='Different source text')
    assert initial != key(docs=(replace(original, chunks=(changed,)),))
    other = document(source='e' * 64)
    assert key(docs=(original, other)) == key(docs=(other, original))
    read_bytes = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: read_bytes(path) +
                        (b'updated prompt' if path.name == 'summarization.md' else b''))
    assert initial != key()


def test_failed_synthesis_reuses_validated_reviews_on_retry(tmp_path):
    cache = AnalysisCache(tmp_path / 'cache.sqlite3')
    source = document()
    async def run(client):
        analyzer = DocumentAnalyzer(client, cache=cache, namespace='same-snapshot')
        return [event async for event in analyzer.events((source,), 'risk_analysis')]
    fallback = asyncio.run(run(FakeClient('citation')))[-1]
    assert fallback['coverage']['documents'][0]['synthesis']['mode'] == 'segment_reviews'
    client = FakeClient()
    result = asyncio.run(run(client))[-1]
    assert result['execution']['reused_steps'] > 0
    assert not any(request.get('response_format') for request in client.requests)
    assert result['coverage']['segments_reviewed'] == result['coverage']['segments_total']


def test_failed_batch_preserves_valid_siblings_for_later_retry(tmp_path):
    path = tmp_path / 'cache.sqlite3'
    source = document()
    async def run(client):
        analyzer = DocumentAnalyzer(client, cache=AnalysisCache(path), namespace='same-snapshot')
        return [event async for event in analyzer.events((source,), 'summarization')]
    with pytest.raises(AnalysisError, match='after bounded recovery: E2'):
        asyncio.run(run(FakeClient('missing')))
    client = FakeClient()
    result = asyncio.run(run(client))[-1]
    sent = [item['evidence_id'] for request in client.requests if request.get('response_format')
            for item in json.loads(request['messages'][1]['content'])]
    assert sent == ['E2']
    assert result['execution']['reused_steps'] == 1
    assert result['coverage']['segments_reviewed'] == result['coverage']['segments_total'] == 2


def test_graph_plan_rejects_stale_and_false_evidence_and_preserves_all_segments():
    source = document(('First. ' * 700, 'Unconnected clause.', 'Related control.'))
    def refs(index, **changes):
        chunk = source.chunks[index]
        ref = {'source_sha256': source.source_sha256, 'ingestion_run_id': source.ingestion_run_id,
               'chunk_index': index, 'start_offset': 0, 'end_offset': 5, 'quote': chunk.raw_text[:5],
               'page_number': index + 1, 'block_id': f'page-{index + 1}-block-0',
               'extraction_method': 'NATIVE'}
        return [dict(ref, **changes)]
    row = {'relation': 'SATISFIES', 'source_refs': refs(0), 'target_refs': refs(2), 'relation_refs': refs(2)}
    plan = plans_from_rows((source,), [row])[source.source_sha256]
    assert plan['edges'] == [[0, 2]]
    groups, citations = prepare((source,))
    fragments = groups[0][1]
    ordered = order_fragments(fragments, citations, source, plan)
    assert sorted(item['evidence_id'] for item in ordered) == sorted(item['evidence_id'] for item in fragments)
    assert ''.join(span['text'] for span in ordered[-1]['spans']) == 'Unconnected clause.'
    for invalid in (refs(2, ingestion_run_id='old-run'), refs(2, quote='false'),
                    refs(2, extraction_method='IMAGE_VLM'), refs(2, block_id='wrong-block')):
        assert plans_from_rows((source,), [dict(row, relation_refs=invalid)])[source.source_sha256]['edges'] == []


@pytest.mark.parametrize('kind', ['summarization', 'risk_analysis'])
def test_api_reuses_answer_without_provider_then_refreshes_and_invalidates(monkeypatch, tmp_path, kind):
    import openai
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import chat
    source = document()
    provider = FakeClient()
    async def ready(*args):
        return ({'doc_id': source.source_sha256, 'ingestion_run_id': source.ingestion_run_id,
                 'chunking_policy_version': source.chunking_policy_version},)
    async def read(ids):
        return (source,)
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-key')
    monkeypatch.setattr(chat, '_ready', ready)
    monkeypatch.setattr(openai, 'AsyncOpenAI', lambda **kwargs: provider)
    app = FastAPI()
    app.state.chat_corpus_reader = NS(read=read)
    app.state.analysis_cache = AnalysisCache(tmp_path / 'cache.sqlite3')
    app.include_router(chat.router)
    with TestClient(app) as client:
        def request(**extra):
            response = client.post('/analysis', json={'kind': kind, 'doc_ids': [source.source_sha256], **extra})
            return [json.loads(line) for line in response.text.splitlines()][-1]
        first = request()
        assert first['type'] == 'result' and first['cache'] == {'hit': False, 'stored': True}
        count = len(provider.requests)
        monkeypatch.delenv('OPENAI_API_KEY')
        # A new cache instance demonstrates reuse across instances, without an LLM key.
        app.state.analysis_cache = AnalysisCache(tmp_path / 'cache.sqlite3')
        second = request()
        assert second['cache']['hit'] and second['execution']['model_calls'] == 0
        assert second['answer'] == first['answer'] and len(provider.requests) == count
        monkeypatch.setenv('OPENAI_API_KEY', 'fake-key')
        refreshed = request(force_refresh=True)
        assert not refreshed['cache']['hit'] and refreshed['execution']['reused_steps'] == 0
        assert len(provider.requests) > count
        source = replace(source, ingestion_run_id='run-2')
        changed = request()
        assert not changed['cache']['hit'] and changed['execution']['model_calls'] > 0


def test_cached_result_is_not_published_if_current_version_changes(monkeypatch, tmp_path):
    import openai
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import chat
    source = document()
    calls, stale = 0, False
    async def ready(*args):
        nonlocal calls
        calls += 1
        return ({'doc_id': source.source_sha256, 'ingestion_run_id': 'run-2' if stale and calls % 2 == 0 else 'run-1',
                 'chunking_policy_version': source.chunking_policy_version},)
    async def read(ids):
        return (source,)
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-key')
    monkeypatch.setattr(chat, '_ready', ready)
    monkeypatch.setattr(openai, 'AsyncOpenAI', lambda **kwargs: FakeClient())
    app = FastAPI()
    app.state.chat_corpus_reader = NS(read=read)
    app.state.analysis_cache = AnalysisCache(tmp_path / 'cache.sqlite3')
    app.include_router(chat.router)
    with TestClient(app) as client:
        payload = {'kind': 'summarization', 'doc_ids': [source.source_sha256]}
        first = client.post('/analysis', json=payload)
        assert json.loads(first.text.splitlines()[-1])['type'] == 'result'
        stale = True
        second = client.post('/analysis', json=payload)
        assert json.loads(second.text.splitlines()[-1])['type'] == 'error'


def test_simultaneous_requests_share_one_generation(monkeypatch, tmp_path):
    import httpx
    import openai
    from fastapi import FastAPI
    from src.api import chat
    source = document()
    class YieldingClient(FakeClient):
        async def create(self, **kwargs):
            await asyncio.sleep(0)
            return await super().create(**kwargs)
    provider = YieldingClient()
    async def ready(*args):
        return ({'doc_id': source.source_sha256, 'ingestion_run_id': source.ingestion_run_id,
                 'chunking_policy_version': source.chunking_policy_version},)
    async def read(ids):
        return (source,)
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-key')
    monkeypatch.setattr(chat, '_ready', ready)
    monkeypatch.setattr(openai, 'AsyncOpenAI', lambda **kwargs: provider)
    app = FastAPI()
    app.state.chat_corpus_reader = NS(read=read)
    app.state.analysis_cache = AnalysisCache(tmp_path / 'cache.sqlite3')
    app.include_router(chat.router)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            payload = {'kind': 'summarization', 'doc_ids': [source.source_sha256]}
            responses = await asyncio.gather(client.post('/analysis', json=payload),
                                             client.post('/analysis', json=payload))
            return [json.loads(response.text.splitlines()[-1]) for response in responses]
    results = asyncio.run(run())
    assert all(result['type'] == 'result' for result in results)
    assert sorted(result['cache']['hit'] for result in results) == [False, True]
    assert len(provider.requests) == sum(result['execution']['model_calls'] for result in results)
