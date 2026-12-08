"""Conversation API for the shared Document Q&A agent and its on-demand skills."""

from __future__ import annotations

import logging
import asyncio
import json
import os
import uuid
from time import perf_counter
from weakref import WeakValueDictionary
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from opentelemetry import context, trace
from opentelemetry.trace import Status, StatusCode
from src.graph.analysis_tracing import analysis_span, _TRACER

from src.graph.document_chat import (
    ChatConfigurationError,
    DocumentScopeError,
    get_ready_documents,
    validate_document_scope,
)

_LOGGER = logging.getLogger(__name__)
router = APIRouter(tags=["Document Chat"])
# shortcut: request coalescing is per process; use a distributed job lock for multiple workers.
_ANALYSIS_LOCKS = WeakValueDictionary()


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['summarization', 'risk_analysis']
    doc_ids: list[str] = Field(min_length=1, max_length=100)
    force_refresh: bool = False


@router.post('/analysis')
async def analyze_documents(request: Request, body: AnalysisRequest):
    """Stream progress and one verified result; never use conversation/retrieval context."""
    from openai import AsyncOpenAI
    from src.graph.document_analysis import AnalysisError, DocumentAnalyzer, VERSION
    from src.graph.analysis_cache import AnalysisCache, analysis_identity
    from src.graph.analysis_graph import load_graph_plans

    parent_context = context.get_current()
    with analysis_span('analysis.readiness', document_count=len(body.doc_ids)):
        ready = await _ready(request, body.doc_ids)
    try:
        scope = validate_document_scope(body.doc_ids, ready)
        with analysis_span('analysis.corpus', document_count=len(scope)):
            documents = tuple(sorted(await request.app.state.chat_corpus_reader.read(list(scope)),
                                     key=lambda doc: doc.source_sha256))
        expected = {item['doc_id']: item for item in ready}
        if {doc.source_sha256 for doc in documents} != set(scope) or any(
            doc.ingestion_run_id != expected[doc.source_sha256]['ingestion_run_id']
            or doc.chunking_policy_version != expected[doc.source_sha256]['chunking_policy_version']
            for doc in documents
        ):
            raise AnalysisError('Document changed before analysis; retry with its current version')
    except (ValueError, AnalysisError) as exc:
        raise HTTPException(409, str(exc)) from exc

    async def verify_current():
        with analysis_span('analysis.verify_current', document_count=len(scope)):
            latest = await _ready(request, list(scope))
            latest_versions = {(row['doc_id'], row['ingestion_run_id'], row['chunking_policy_version'])
                               for row in latest}
            snapshot = {(doc.source_sha256, doc.ingestion_run_id, doc.chunking_policy_version)
                        for doc in documents}
            if latest_versions != snapshot:
                raise AnalysisError('Document version changed during review; rerun the analysis')

    async def produce():
        yield {'type': 'progress', 'stage': 'checking_cache'}
        with analysis_span('analysis.graph.plan', document_count=len(documents)) as span:
            plans = await load_graph_plans(getattr(request.app.state, 'db', None), documents)
            span.set_attribute('graph.connection_count', sum(len(plan['edges']) for plan in plans.values()))
            span.set_attribute('graph.unavailable', any(plan['mode'] == 'graph_unavailable_document_order'
                                                       for plan in plans.values()))
        model = os.getenv('CHAT_MODEL') or 'gpt-4o-mini'
        with analysis_span('analysis.cache.identity'):
            namespace = await asyncio.to_thread(analysis_identity, documents, body.kind, model, plans,
                                               os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1')
        cache = getattr(request.app.state, 'analysis_cache', None) or AnalysisCache()
        key = namespace + ':result'
        lock = _ANALYSIS_LOCKS.setdefault(key, asyncio.Lock())
        wait_started = perf_counter()
        async with lock:
            trace.get_current_span().set_attribute('cache.lock_wait_ms', (perf_counter() - wait_started) * 1000)
            if not body.force_refresh:
                entry = await asyncio.to_thread(cache.get, key)
                result = entry['value'] if entry else None
                coverage = result.get('coverage', {}) if isinstance(result, dict) else {}
                if (isinstance(result, dict) and result.get('type') == 'result' and result.get('answer')
                        and result.get('analysis_version') == VERSION
                        and result.get('doc_ids') == [doc.source_sha256 for doc in documents]
                        and isinstance(coverage, dict) and type(coverage.get('segments_total')) is int
                        and coverage.get('segments_total', 0) > 0
                        and coverage.get('segments_total') == coverage.get('segments_reviewed')):
                    await verify_current()
                    result['cache'] = {'hit': True, 'stored': True, 'created_at': entry['created_at']}
                    result['execution'] = {'model_calls': 0, 'reused_steps': 0}
                    yield result
                    return
            if not os.getenv('OPENAI_API_KEY'):
                raise AnalysisError('No cached result is available; generation requires OPENAI_API_KEY')
            async with AsyncOpenAI(timeout=120.0, max_retries=1) as client:
                analyzer = DocumentAnalyzer(client, model, cache=cache, namespace=namespace,
                                            plans=plans, use_cache=not body.force_refresh)
                async for event in analyzer.events(documents, body.kind):
                    if event['type'] == 'result':
                        await verify_current()
                        overview_complete = all(item.get('synthesis', {}).get('mode') != 'segment_reviews'
                                                for item in event['coverage']['documents'])
                        stored = await asyncio.to_thread(cache.put, key, event) if overview_complete else False
                        event['cache'] = {'hit': False, 'stored': stored}
                        if not overview_complete:
                            event['cache']['reason'] = 'synthesis_incomplete'
                    yield event

    async def stream():
        run_span = _TRACER.start_span('analysis.run', context=parent_context,
                                      attributes={'analysis.kind': body.kind, 'document_count': len(documents),
                                                  'force_refresh': body.force_refresh})
        span_context = run_span.get_span_context()
        trace_id = format(span_context.trace_id, '032x') if span_context.is_valid else None
        events = produce()
        pending = None
        completed = False
        failed = False

        async def next_event():
            # Each anext runs in a new task: never leave a current-span context open across a yield.
            with trace.use_span(run_span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
                return await anext(events)

        try:
            while True:
                pending = asyncio.create_task(next_event())
                while not pending.done():
                    done, _ = await asyncio.wait({pending}, timeout=15)
                    if not done:
                        yield json.dumps({'type': 'heartbeat'}) + '\n'
                try:
                    event = pending.result()
                except StopAsyncIteration:
                    break
                event['trace_id'] = trace_id
                if event['type'] == 'result':
                    completed = True
                    run_span.set_attribute('cache.hit', event.get('cache', {}).get('hit', False))
                    run_span.set_attribute('model_calls', event.get('execution', {}).get('model_calls', 0))
                    run_span.set_attribute('reused_steps', event.get('execution', {}).get('reused_steps', 0))
                    run_span.set_attribute('segments_reviewed', event['coverage']['segments_reviewed'])
                    run_span.set_attribute('synthesis.fallback', any(
                        item.get('synthesis', {}).get('mode') == 'segment_reviews'
                        for item in event['coverage']['documents']))
                elif event['type'] == 'progress':
                    run_span.add_event('analysis.progress', {key: event[key] for key in ('stage', 'reviewed', 'total')
                                                              if key in event})
                yield json.dumps(event, ensure_ascii=False) + '\n'
        except Exception as exc:
            failed = True
            run_span.set_attribute('error.type', type(exc).__name__)
            run_span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            _LOGGER.exception('Full-document analysis failed; trace_id=%s', trace_id)
            yield json.dumps({'type': 'error', 'trace_id': trace_id, 'message':
                'The full review could not be completed or validated. No complete result was published. '
                'Check backend logs and retry; saved validated review steps can be reused.'}) + '\n'
        finally:
            try:
                if pending is not None and not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                await events.aclose()
            finally:
                run_span.set_attribute('analysis.completed', completed)
                if not completed:
                    run_span.set_attribute('analysis.incomplete', True)
                    if not failed:
                        run_span.set_attribute('analysis.cancelled', True)
                        run_span.set_status(Status(StatusCode.ERROR, 'cancelled'))
                run_span.end()

    return StreamingResponse(stream(), media_type='application/x-ndjson',
                             headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str | None = Field(default=None, max_length=160)
    doc_ids: list[str] | None = None


class ConversationRename(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=160)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=10000)
    doc_ids: list[str] | None = None
    skill_hint: Literal["risk_analysis", "summarization"] | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    citations: list[dict]
    doc_ids: list[str]


def _runtime(request: Request):
    runtime = getattr(request.app.state, "chat_runtime", None)
    if runtime is None:
        raise HTTPException(
            status_code=503,
            detail="Document chat is unavailable; configure chat model and Supabase Postgres settings",
        )
    return runtime


async def _ready(request: Request, source_hashes: list[str] | tuple[str, ...] | None = None):
    reader = getattr(request.app.state, "chat_corpus_reader", None)
    db = getattr(request.app.state, "db", None)
    if reader is None or db is None:
        raise HTTPException(status_code=503, detail="Document readiness could not be verified")
    try:
        return await get_ready_documents(db, reader, source_hashes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ChatConfigurationError as exc:
        _LOGGER.exception("Chat corpus readiness validation failed")
        raise HTTPException(status_code=503, detail="Document ingestion status could not be verified") from exc


def _conversation_json(item):
    return {
        "conversation_id": item.id,
        "title": item.title,
        "doc_ids": list(item.doc_ids),
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


@router.post("/chat/conversations", status_code=status.HTTP_201_CREATED)
async def create_conversation(request: Request, body: ConversationCreate):
    runtime = _runtime(request)
    ready = await _ready(request, body.doc_ids)
    try:
        scope = validate_document_scope(body.doc_ids, ready)
        if not scope:
            raise HTTPException(status_code=409, detail={"code": "NO_FULLY_INGESTED_DOCUMENTS"})
    except DocumentScopeError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "DOCUMENT_NOT_FULLY_INGESTED", "document_ids": list(exc.unavailable)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    title = (body.title or "New conversation").strip() or "New conversation"
    item = await runtime.persistence.store.create(str(uuid.uuid4()), title, scope)
    return _conversation_json(item)


@router.get("/chat/documents")
async def list_ready_documents(request: Request):
    _runtime(request)
    return {"documents": list(await _ready(request))}


@router.get("/chat/conversations")
async def list_conversations(request: Request):
    runtime = _runtime(request)
    return {"conversations": [_conversation_json(item) for item in await runtime.persistence.store.list()]}


@router.get("/chat/conversations/{conversation_id}")
async def get_conversation(request: Request, conversation_id: str):
    runtime = _runtime(request)
    try:
        item = await runtime.persistence.store.get(str(uuid.UUID(conversation_id)))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Conversation was not found") from exc
    if item is None:
        raise HTTPException(status_code=404, detail="Conversation was not found")
    try:
        messages = await runtime.history(item.id)
    except Exception as exc:
        _LOGGER.exception("Could not load chat checkpoint")
        raise HTTPException(status_code=503, detail="Conversation history could not be loaded") from exc
    return {**_conversation_json(item), "messages": list(messages)}


@router.patch("/chat/conversations/{conversation_id}")
async def rename_conversation(request: Request, conversation_id: str, body: ConversationRename):
    runtime = _runtime(request)
    if not body.title.strip():
        raise HTTPException(status_code=422, detail="Conversation title cannot be blank")
    try:
        identifier = str(uuid.UUID(conversation_id))
        item = await runtime.persistence.store.rename(identifier, body.title.strip())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Conversation was not found") from exc
    if item is None:
        raise HTTPException(status_code=404, detail="Conversation was not found")
    return _conversation_json(item)


@router.delete("/chat/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(request: Request, conversation_id: str):
    runtime = _runtime(request)
    try:
        identifier = str(uuid.UUID(conversation_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Conversation was not found") from exc
    try:
        existing = await runtime.persistence.store.get(identifier)
        if existing is None:
            raise HTTPException(status_code=404, detail="Conversation was not found")
        await runtime.persistence.checkpointer.adelete_thread(identifier)
        await runtime.persistence.store.delete(identifier)
    except HTTPException:
        raise
    except Exception as exc:
        _LOGGER.exception("Could not delete chat thread")
        raise HTTPException(status_code=503, detail="Conversation could not be deleted") from exc


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest):
    runtime = _runtime(request)
    existing_item = None
    if body.conversation_id is not None:
        try:
            identifier = str(uuid.UUID(body.conversation_id))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Conversation was not found") from exc
        existing_item = await runtime.persistence.store.get(identifier)
        if existing_item is None:
            raise HTTPException(status_code=404, detail="Conversation was not found")
    source_hashes = body.doc_ids if body.doc_ids is not None else (existing_item.doc_ids if existing_item else None)
    ready = await _ready(request, source_hashes)
    try:
        if existing_item is None:
            scope = validate_document_scope(body.doc_ids, ready)
            if not scope:
                raise HTTPException(status_code=409, detail={"code": "NO_FULLY_INGESTED_DOCUMENTS"})
            item = await runtime.persistence.store.create(
                str(uuid.uuid4()),
                body.message.strip()[:80] or "New conversation",
                scope,
            )
        else:
            item = existing_item
            identifier = item.id
            scope = validate_document_scope(body.doc_ids if body.doc_ids is not None else item.doc_ids, ready)
            if scope != item.doc_ids:
                item = await runtime.persistence.store.update_scope(identifier, scope)
                assert item is not None
    except DocumentScopeError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "DOCUMENT_NOT_FULLY_INGESTED", "document_ids": list(exc.unavailable)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        answer, citations = await runtime.run(
            conversation_id=item.id,
            message=body.message.strip(),
            doc_ids=scope,
            ready_documents=ready,
            skill_hint=body.skill_hint,
        )
        await runtime.persistence.store.touch(item.id)
        return ChatResponse(
            conversation_id=item.id,
            answer=answer,
            citations=list(citations),
            doc_ids=list(scope),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        _LOGGER.exception("Document chat request failed")
        raise HTTPException(
            status_code=503,
            detail="The answer could not be completed; retry the message in this conversation",
        ) from exc
