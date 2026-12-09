import asyncio
import hashlib
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, LiteralString

import httpx
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from neo4j.exceptions import AuthError, DriverError, ServiceUnavailable, SessionExpired
from pydantic import BaseModel

from src.infrastructure.neo4j_client import DbConnect, create_db_connect, run_query
from src.graph.ingestion_indexer import IngestionGraphIndexer
from src.graph.embeddings import EmbeddingConfig, create_embedding_provider
from src.graph.retrieval import (
    FullTextRetriever,
    HybridRetriever,
    VectorRetriever,
    VisualGraphRetriever,
)
from src.api.upload_limits import UploadBodyLimitMiddleware
from src.api.ingestion_progress import IngestionProgress, IngestionProgressStore
from src.ingestion.pipeline import (
    ChunkDisposition,
    CPCRIngestionResponse,
    INGESTION_ROUTING_POLICY_VERSION,
    classify_page_continuity,
    ingest_pdf,
    revise_chunks_after_cpcr,
)
from src.ingestion.parser_worker.exceptions import (
    ParserWorkerError,
    ParserWorkerTimeout,
)
from src.ingestion.parser_worker.limits import MAX_PDF_PAGES, MAX_PDF_SIZE_BYTES
from src.ingestion.parser_worker.runner import ParserWorkerRunner
from src.ingestion.provenance.supabase_store import SupabaseProvenanceStore
from src.ingestion.provenance.image_asset_resolver import SupabaseImageAssetResolver
from src.api.graph import router as graph_router
from src.api.chat import router as chat_router
from src.ingestion.screening.image_screening import (
    add_admitted_image_ocr,
    attach_image_screening_results,
    screen_image_crops,
)
from src.ingestion.screening.image_vlm import (
    VisualVlmConfig,
    add_admitted_visual_descriptions,
    create_visual_description_provider,
    describe_eligible_images,
)
from src.ingestion.preflight import InvalidPdfError
from src.ingestion.router import route_document
from src.ingestion.scaledown_client import ScaleDownClient
from src.ingestion.scaledown_client import ScaleDownError, ScaleDownTimeoutError
from src.ingestion.scaledown_extraction import (
    MAX_PAGE_RECOVERY_CONCURRENCY,
    recover_escalated_pages,
)
from src.observability.telemetry import configure_telemetry
from src.security.ingestion_screening.contracts import DocumentContext
from src.security.ingestion_screening.enums import AdmissionDecision, TrustTier
from src.security.ingestion_screening.file_gate import (
    ClamAVScanner,
    FileGateError,
    apply_pdf_structure_inspection,
    screen_pdf_file,
)
from src.security.ingestion_screening.policy import ScreeningPolicy
from src.security.ingestion_screening.screening_service import ScreeningService

_TRACER = trace.get_tracer("graph_rag.api")
_LOGGER = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    health: str
class ReadinessResponse(BaseModel):
    status: str
    test_value: str
class ErrorResponse(BaseModel):
    detail: str
class IngestionProgressResponse(BaseModel):
    progress_id: str
    status: Literal["processing", "succeeded", "failed"]
    stage: str
    message: str
    percent: int
    step: int
    total_steps: int
    error_code: str | None = None
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Application starting up...")
    load_dotenv()
    provider, _ = configure_telemetry()
    scaledown_http_client = httpx.AsyncClient(timeout=30.0)
    app.state.scaledown_http_client = scaledown_http_client
    app.state.scaledown_recovery_semaphore = asyncio.Semaphore(
        MAX_PAGE_RECOVERY_CONCURRENCY
    )
    app.state.scaledown_client = ScaleDownClient(
        http_client=scaledown_http_client
    )
    parser_worker = ParserWorkerRunner()
    app.state.parser_worker = parser_worker
    db_connection = None
    instrumented = False
    app.state.image_vlm_provider = None
    app.state.embedding_provider = None
    app.state.multimodal_retriever = None
    app.state.visual_graph_retriever = None
    app.state.chat_runtime = None
    app.state.chat_persistence = None
    app.state.chat_corpus_reader = None
    app.state.ingestion_graph_indexer = None
    app.state.chat_openai_client = None
    embedding_config = None
    vector_retriever = None
    fulltext_retriever = None
    try:
        screening_policy = ScreeningPolicy()
        malware_scanner = ClamAVScanner()
        await run_in_threadpool(malware_scanner.initialize)
        app.state.screening_policy = screening_policy
        app.state.screening_service = ScreeningService(screening_policy)
        supabase_url = os.environ.get("SUPABASE_URL")
        supabase_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        if bool(supabase_url) != bool(supabase_key):
            raise RuntimeError(
                "Set both SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY, or neither"
            )
        app.state.provenance_store = (
            SupabaseProvenanceStore(
                supabase_url, supabase_key, scaledown_http_client
            )
            if supabase_url and supabase_key
            else None
        )
        app.state.image_asset_resolver = (
            SupabaseImageAssetResolver(supabase_url, supabase_key, scaledown_http_client)
            if supabase_url and supabase_key
            else None
        )
        if supabase_url is not None and supabase_key is not None:
            from src.graph.corpus_reader import SupabaseCorpusReader
            app.state.chat_corpus_reader = SupabaseCorpusReader(
                supabase_url, supabase_key, scaledown_http_client
            )
        app.state.image_vlm_config = VisualVlmConfig.from_env()
        if app.state.image_vlm_config is not None and app.state.provenance_store is None:
            raise RuntimeError("VLM descriptions require the configured Supabase provenance store")
        app.state.image_vlm_provider = (
            create_visual_description_provider(app.state.image_vlm_config)
            if app.state.image_vlm_config is not None
            else None
        )
        app.state.malware_scanner = malware_scanner
        await parser_worker.start()
        FastAPIInstrumentor.instrument_app(app)
        instrumented = True

        db_connection = create_db_connect()
        app.state.db = db_connection
        if app.state.chat_corpus_reader is not None:
            app.state.ingestion_graph_indexer = IngestionGraphIndexer(
                app.state.chat_corpus_reader,
                db_connection,
            )
        if any(os.environ.get(key) for key in (
            "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS"
        )):
            embedding_config = EmbeddingConfig.from_env()
            app.state.embedding_provider = create_embedding_provider(embedding_config)
            scoped_search = os.getenv("RAG_SCOPED_SEARCH_ENABLED", "").strip().lower() == "true"
            vector_retriever = VectorRetriever(
                db_connection, app.state.embedding_provider, embedding_config,
                image_asset_resolver=app.state.image_asset_resolver,
                scoped_search_enabled=scoped_search,
            )
            fulltext_retriever = FullTextRetriever(
                db_connection, image_asset_resolver=app.state.image_asset_resolver,
                scoped_search_enabled=scoped_search,
            )
            app.state.multimodal_retriever = HybridRetriever(
                vector_retriever, fulltext_retriever,
                image_asset_resolver=app.state.image_asset_resolver,
            )
            app.state.visual_graph_retriever = VisualGraphRetriever(
                db_connection, image_asset_resolver=app.state.image_asset_resolver,
            )

        chat_database_url = os.environ.get("SUPABASE_DATABASE_URL")
        if chat_database_url:
            if app.state.embedding_provider is None or app.state.multimodal_retriever is None:
                raise RuntimeError(
                    "Document chat needs explicit embedding settings and configured Neo4j retrieval"
                )
            if app.state.chat_corpus_reader is None:
                raise RuntimeError(
                    "Document chat needs SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY to verify ingestion status"
                )
            from openai import AsyncOpenAI
            from src.graph.chat_persistence import open_chat_persistence
            from src.graph.document_chat import ChatRuntime

            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is required for the Document Q&A model")
            app.state.chat_persistence = await open_chat_persistence(chat_database_url)
            app.state.chat_openai_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
            app.state.chat_runtime = ChatRuntime(
                persistence=app.state.chat_persistence,
                openai_client=app.state.chat_openai_client,
                scaledown_http_client=scaledown_http_client,
                retriever=app.state.multimodal_retriever,
                fulltext=fulltext_retriever,
                vector=vector_retriever,
                visual_graph=app.state.visual_graph_retriever,
                db=db_connection,
                document_reader=app.state.chat_corpus_reader,
                image_asset_resolver=app.state.image_asset_resolver,
                embedding_config=embedding_config,
            )

        yield
    finally:
        chat_client = getattr(app.state, "chat_openai_client", None)
        if chat_client is not None:
            try:
                await chat_client.close()
            except Exception:
                _LOGGER.warning("Failed to close Document Q&A model client")
        chat_persistence = getattr(app.state, "chat_persistence", None)
        if chat_persistence is not None:
            try:
                await chat_persistence.close()
            except Exception:
                _LOGGER.warning("Failed to close chat persistence connections")
        vlm_provider = getattr(app.state, "image_vlm_provider", None)
        if vlm_provider is not None:
            try:
                await vlm_provider.aclose()
            except Exception:
                _LOGGER.warning("Failed to close OpenAI visual-description client")
        embedding_provider = getattr(app.state, "embedding_provider", None)
        if embedding_provider is not None:
            try:
                await embedding_provider.aclose()
            except Exception:
                _LOGGER.warning("Failed to close embedding provider client")
        try:
            if instrumented:
                FastAPIInstrumentor.uninstrument_app(app)
        finally:
            try:
                await parser_worker.close()
            finally:
                try:
                    if db_connection is not None:
                        await db_connection.close()
                finally:
                    try:
                        await scaledown_http_client.aclose()
                    finally:
                        try:
                            provider.force_flush(timeout_millis=10000)
                        finally:
                            provider.shutdown()
    print("Application shutting down...")
load_dotenv()
app=FastAPI(lifespan=lifespan, title="CogniLex - Legal RAG API")
app.state.ingestion_progress = IngestionProgressStore()
frontend_origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Ingestion-Progress-ID"],
)
app.include_router(graph_router)
app.include_router(chat_router)
MAX_INGESTION_UPLOAD_BYTES = MAX_PDF_SIZE_BYTES
MULTIPART_REQUEST_OVERHEAD_BYTES = 1024 * 1024
MAX_BATCH_PDF_FILES = 10
MAX_BATCH_CONCURRENCY = 2
app.add_middleware(
    UploadBodyLimitMiddleware,
    max_request_bytes=(
        MAX_INGESTION_UPLOAD_BYTES + MULTIPART_REQUEST_OVERHEAD_BYTES
    ),
)
def get_db(request:Request)->DbConnect:
    return request.app.state.db

@app.get("/health",summary="Check API liveness",description=("Reports whether the API process is running. ""Does not check external dependencies such as Neo4j."),tags=["Health"],response_description="The API process is alive.",response_model=HealthResponse)
def check_health():
    return {"health":"System is healthy"}


@app.post(
    "/ingestion",
    summary="Ingest a PDF",
    description=(
        "Runs PDF preflight, page routing, parsing, chunking, screening and "
        "page continuity review, then adds bounded source-backed context to "
        "positive paragraph continuations. Returns revised chunks, chunk "
        "disposition codes, and image crops with OCR/admission status. CPCR "
        "details and canonical output are not included."
    ),
    tags=["Ingestion"],
    response_model=CPCRIngestionResponse,
)
async def ingest_pdf_endpoint(
    request: Request, file: UploadFile = File(...)
) -> CPCRIngestionResponse:
    progress_id_header = request.headers.get("X-Ingestion-Progress-ID")
    progress_id = None
    if progress_id_header:
        try:
            progress_id = uuid.UUID(progress_id_header).hex
        except ValueError as exc:
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "INVALID_INGESTION_PROGRESS_ID"},
            ) from exc
        request.app.state.ingestion_progress.start(progress_id)

    state = _PdfProcessingState(
        ingestion_run_id=uuid.uuid4().hex,
        progress_id=progress_id,
    )
    try:
        result = await _process_pdf_upload(request, file, state=state)
    except HTTPException as exc:
        if progress_id is not None:
            detail = exc.detail
            error_code = (
                detail.get("code")
                if isinstance(detail, dict) and isinstance(detail.get("code"), str)
                else f"HTTP_{exc.status_code}"
            )
            request.app.state.ingestion_progress.fail(progress_id, error_code)
        raise
    except Exception:
        if progress_id is not None:
            request.app.state.ingestion_progress.fail(
                progress_id, "INGESTION_INTERNAL_ERROR"
            )
        raise
    if progress_id is not None:
        request.app.state.ingestion_progress.succeed(progress_id)
    return result.response


@app.get(
    "/ingestion/progress/{progress_id}",
    summary="Get PDF ingestion progress",
    tags=["Ingestion"],
    response_model=IngestionProgressResponse,
)
async def get_ingestion_progress(
    request: Request, progress_id: str
) -> IngestionProgressResponse:
    try:
        normalized_progress_id = uuid.UUID(progress_id).hex
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "INGESTION_PROGRESS_NOT_FOUND"},
        ) from exc
    progress: IngestionProgress | None = request.app.state.ingestion_progress.get(
        normalized_progress_id
    )
    if progress is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "INGESTION_PROGRESS_NOT_FOUND"},
        )
    return IngestionProgressResponse(**progress.__dict__)


class BatchIngestionFileResult(BaseModel):
    document_id: str | None
    ingestion_run_id: str
    filename: str
    status: Literal["SUCCEEDED", "FAILED"]
    page_count: int | None
    chunk_count: int | None
    failure_code: str | None = None


class BatchIngestionResponse(BaseModel):
    batch_id: str
    files: tuple[BatchIngestionFileResult, ...]


@dataclass
class _PdfProcessingState:
    ingestion_run_id: str
    progress_id: str | None = None
    document_id: str | None = None
    page_count: int | None = None
    chunk_count: int | None = None


@dataclass(frozen=True)
class _ProcessedPdf:
    response: CPCRIngestionResponse
    document_id: str


@app.post(
    "/ingestion/batch",
    summary="Ingest a batch of PDFs",
    description=(
        "Processes each PDF independently with bounded concurrency. The "
        "response contains per-file status and counts, never chunks or images."
    ),
    tags=["Ingestion"],
    response_model=BatchIngestionResponse,
)
async def ingest_pdf_batch_endpoint(
    request: Request, files: list[UploadFile] = File(...)
) -> BatchIngestionResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "BATCH_EMPTY"},
        )
    if len(files) > MAX_BATCH_PDF_FILES:
        for file in files:
            await file.close()
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={"code": "BATCH_FILE_COUNT_EXCEEDED"},
        )

    batch_id = uuid.uuid4().hex
    semaphore = asyncio.Semaphore(MAX_BATCH_CONCURRENCY)

    async def process_one(file: UploadFile) -> BatchIngestionFileResult:
        state = _PdfProcessingState(ingestion_run_id=uuid.uuid4().hex)
        filename = file.filename or "upload.pdf"
        try:
            async with semaphore:
                result = await _process_pdf_upload(request, file, state=state)
            return BatchIngestionFileResult(
                document_id=result.document_id,
                ingestion_run_id=state.ingestion_run_id,
                filename=filename,
                status="SUCCEEDED",
                page_count=state.page_count,
                chunk_count=state.chunk_count,
            )
        except HTTPException as exc:
            detail = exc.detail
            failure_code = (
                detail.get("code")
                if isinstance(detail, dict) and isinstance(detail.get("code"), str)
                else f"HTTP_{exc.status_code}"
            )
            return BatchIngestionFileResult(
                document_id=state.document_id,
                ingestion_run_id=state.ingestion_run_id,
                filename=filename,
                status="FAILED",
                page_count=state.page_count,
                chunk_count=state.chunk_count,
                failure_code=failure_code,
            )
        except Exception:
            _LOGGER.exception("Unexpected batch ingestion failure for %s", filename)
            return BatchIngestionFileResult(
                document_id=state.document_id,
                ingestion_run_id=state.ingestion_run_id,
                filename=filename,
                status="FAILED",
                page_count=state.page_count,
                chunk_count=state.chunk_count,
                failure_code="INGESTION_INTERNAL_ERROR",
            )

    results = await asyncio.gather(*(process_one(file) for file in files))
    return BatchIngestionResponse(batch_id=batch_id, files=tuple(results))


async def _process_pdf_upload(
    request: Request,
    file: UploadFile,
    *,
    state: _PdfProcessingState | None = None,
) -> _ProcessedPdf:
    state = state or _PdfProcessingState(ingestion_run_id=uuid.uuid4().hex)
    ingestion_run_id = state.ingestion_run_id
    def update_progress(stage: str) -> None:
        if state.progress_id is not None:
            request.app.state.ingestion_progress.update(state.progress_id, stage)

    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload must be a PDF file",
        )
    graph_indexer = getattr(request.app.state, "ingestion_graph_indexer", None)
    if graph_indexer is None:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "GRAPH_INDEXING_NOT_CONFIGURED"},
        )

    with TemporaryDirectory(prefix="graph-rag-ingestion-") as temp_dir:
        source = Path(temp_dir) / "upload.pdf"
        total_bytes = 0
        try:
            with source.open("wb") as destination:
                while data := await file.read(1024 * 1024):
                    total_bytes += len(data)
                    if total_bytes > MAX_INGESTION_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail="PDF upload exceeds the 50 MiB limit",
                        )
                    destination.write(data)
            if total_bytes == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded PDF is empty",
                )
            update_progress("file_screening")
            screening_policy = request.app.state.screening_policy
            try:
                with _TRACER.start_as_current_span("ingestion.file_gate") as span:
                    raw_file_screening = await run_in_threadpool(
                        screen_pdf_file,
                        source,
                        policy=screening_policy,
                        scanner=request.app.state.malware_scanner,
                        filename=file.filename,
                    )
                    structure_inspection = (
                        await request.app.state.parser_worker.inspect_pdf(
                            source,
                            max_pdf_objects=screening_policy.max_pdf_objects,
                        )
                    )
                    file_screening = apply_pdf_structure_inspection(
                        raw_file_screening,
                        structure_inspection,
                        policy=screening_policy,
                        scanner=request.app.state.malware_scanner,
                    )
                    span.set_attribute(
                        "ingestion.screening.file_decision",
                        file_screening.decision.value,
                    )
                    state.page_count = file_screening.page_count
                    state.document_id = file_screening.source_sha256
                    span.set_attribute(
                        "ingestion.screening.file_bytes",
                        file_screening.file_size_bytes,
                    )
            except FileGateError as exc:
                error_status = (
                    status.HTTP_503_SERVICE_UNAVAILABLE
                    if "SCANNER" in exc.record.justification_codes[0]
                    else status.HTTP_422_UNPROCESSABLE_ENTITY
                )
                raise HTTPException(
                    status_code=error_status,
                    detail={
                        "code": exc.record.justification_codes[0],
                        "request_id": ingestion_run_id,
                    },
                ) from exc
            update_progress("parsing_pdf")
            with _TRACER.start_as_current_span("ingestion.parser_worker") as span:
                parsed = await request.app.state.parser_worker.parse_pdf(
                    source,
                    INGESTION_ROUTING_POLICY_VERSION,
                    page_count=file_screening.page_count,
                )
                if parsed.features is None or parsed.route_plan is None or parsed.canonical is None:
                    raise ParserWorkerError("Parser worker returned an incomplete document")
                features = parsed.features
                route_plan = parsed.route_plan
                canonical = parsed.canonical
                span.set_attribute("ingestion.parser_worker.page_count", features.page_count)
            expected_route_plan = route_document(
                features, INGESTION_ROUTING_POLICY_VERSION
            )
            if route_plan != expected_route_plan:
                raise ParserWorkerError("Worker returned a route plan that failed validation")
            if features.page_count > MAX_PDF_PAGES:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="PDF exceeds the parser worker's 500-page limit",
                )
            if file_screening.source_sha256 != features.content_sha256:
                raise ParserWorkerError("Worker preflight digest differs from G0")
            if file_screening.page_count != features.page_count:
                raise ParserWorkerError("Worker preflight page count differs from G0")
            if file_screening.file_size_bytes != features.file_size_bytes:
                raise ParserWorkerError("Worker preflight file size differs from G0")
            update_progress("recovering_pages")
            with _TRACER.start_as_current_span(
                "ingestion.scaledown_extract_fallback"
            ) as span:
                canonical = await recover_escalated_pages(
                    source,
                    canonical,
                    route_plan,
                    page_exporter=request.app.state.parser_worker,
                    text_extractor=request.app.state.scaledown_client,
                    concurrency_semaphore=(
                        request.app.state.scaledown_recovery_semaphore
                    ),
                )
                recovered_pages = sum(
                    page.parser == "SCALEDOWN_EXTRACT"
                    for page in canonical.pages
                )
                span.set_attribute(
                    "ingestion.scaledown_extract.recovered_pages",
                    recovered_pages,
                )
            worker_crops = await request.app.state.parser_worker.crop_unrecognized_images(
                source, canonical
            )
            prepared_image_crops = worker_crops
            update_progress("screening_images")
            with _TRACER.start_as_current_span("ingestion.image_ocr_screening") as span:
                image_screening_results = await screen_image_crops(
                    prepared_image_crops,
                    ocr=request.app.state.parser_worker,
                    screening_service=request.app.state.screening_service,
                )
                span.set_attribute(
                    "ingestion.image_ocr.count", len(image_screening_results)
                )
                span.set_attribute(
                    "ingestion.image_ocr.failed",
                    sum(item.ocr_status == "FAILED" for item in image_screening_results),
                )
                span.set_attribute(
                    "ingestion.image_ocr.admitted",
                    sum(item.ocr_text is not None for item in image_screening_results),
                )
            canonical = add_admitted_image_ocr(canonical, image_screening_results)
            image_vlm_results = ()
            vlm_config = request.app.state.image_vlm_config
            vlm_provider = request.app.state.image_vlm_provider
            if vlm_config is not None and vlm_provider is not None:
                canonical_without_vlm = canonical
                try:
                    with _TRACER.start_as_current_span(
                        "ingestion.image_vlm_description"
                    ) as span:
                        image_vlm_results = await describe_eligible_images(
                            prepared_image_crops,
                            image_screening_results,
                            config=vlm_config,
                            provider=vlm_provider,
                            screening_service=request.app.state.screening_service,
                        )
                        span.set_attribute("ingestion.image_vlm.candidates", len(image_vlm_results))
                        span.set_attribute(
                            "ingestion.image_vlm.admitted",
                            sum(item.status == "ADMITTED" for item in image_vlm_results),
                        )
                        span.set_attribute(
                            "ingestion.image_vlm.failed",
                            sum(item.status == "FAILED" for item in image_vlm_results),
                        )
                        span.set_attribute(
                            "ingestion.image_vlm.input_tokens",
                            sum(item.input_tokens for item in image_vlm_results),
                        )
                        span.set_attribute(
                            "ingestion.image_vlm.output_tokens",
                            sum(item.output_tokens for item in image_vlm_results),
                        )
                    canonical = add_admitted_visual_descriptions(
                        canonical, image_vlm_results
                    )
                except Exception as exc:
                    _LOGGER.warning(
                        "Visual description failed; continuing ingestion without VLM blocks",
                        extra={"ingestion_run_id": ingestion_run_id,
                               "error_type": type(exc).__name__},
                    )
                    image_vlm_results = ()
                    canonical = canonical_without_vlm
            update_progress("chunking")
            ingestion = await run_in_threadpool(
                ingest_pdf,
                file_screening=file_screening,
                preflight_features=features,
                prepared_route_plan=route_plan,
                parsed_canonical_document=canonical,
                prepared_image_crops=prepared_image_crops,
            )
            state.chunk_count = len(ingestion.chunking.document.chunks)
            if ingestion.chunking.report.outcome in {"PARTIAL", "FAILED"}:
                failed_pages = [
                    page.page_number
                    for page in ingestion.canonical.pages
                    if page.status == "FAILED"
                ]
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={
                        "code": "INGESTION_INCOMPLETE",
                        "failed_pages": failed_pages,
                    },
                )
            if (
                ingestion.chunking.report.outcome == "NO_CONTENT"
                and not ingestion.unrecognized_images
            ):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={"code": "NO_ELIGIBLE_CONTENT"},
                )
            canonical_payload = ingestion.canonical.model_dump(mode="json")
            for page in canonical_payload["pages"]:
                for block in page["blocks"]:
                    # Keep the pre-M1 digest representation byte-compatible for
                    # native blocks; serialize the new metadata only for OCR.
                    if block.get("extraction_method") == "NATIVE":
                        block.pop("extraction_method", None)
                    if block.get("source_image_block_id") is None:
                        block.pop("source_image_block_id", None)
                    if block.get("ocr_text_sha256") is None:
                        block.pop("ocr_text_sha256", None)
                    if block.get("visual_description_sha256") is None:
                        block.pop("visual_description_sha256", None)
                    if block.get("visual_model_provider") is None:
                        block.pop("visual_model_provider", None)
                    if block.get("visual_model") is None:
                        block.pop("visual_model", None)
                    if block.get("visual_prompt_version") is None:
                        block.pop("visual_prompt_version", None)
                    if block.get("derived_order") is None:
                        block.pop("derived_order", None)
            canonical_json = json.dumps(
                canonical_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            document_context = DocumentContext(
                source_id=ingestion.document_id,
                tenant_id=None,
                uploader_id=None,
                ingestion_run_id=ingestion_run_id,
                source_sha256=ingestion.features.content_sha256,
                canonical_document_digest=hashlib.sha256(
                    canonical_json.encode("utf-8")
                ).hexdigest(),
                chunking_policy_version=ingestion.chunking.document.policy_version,
                source_page_count=ingestion.features.page_count,
                trust_tier=TrustTier.T3_UNAUTHENTICATED_EXTERNAL,
            )
            try:
                update_progress("screening_chunks")
                with _TRACER.start_as_current_span("ingestion.screening") as span:
                    screened = await request.app.state.screening_service.screen_batch(
                        ingestion.chunking.document.chunks,
                        document_context,
                        document_id=ingestion.document_id,
                        file_screening=file_screening,
                    )
                    span.set_attribute(
                        "ingestion.screening.chunks",
                        len(screened.report.chunk_results),
                    )
                    span.set_attribute(
                        "ingestion.screening.quarantined",
                        sum(
                            record.decision == AdmissionDecision.QUARANTINED
                            for record in screened.admission_records
                        ),
                    )
                    span.set_attribute(
                        "ingestion.screening.rejected",
                        sum(
                            record.decision == AdmissionDecision.REJECTED
                            for record in screened.admission_records
                        ),
                    )
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "code": "SCREENING_FAILED",
                        "decision": AdmissionDecision.QUARANTINED.value,
                    },
                ) from exc
            try:
                response_images = attach_image_screening_results(
                    ingestion.unrecognized_images, image_screening_results
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={"code": "IMAGE_SCREENING_ALIGNMENT_FAILED"},
                ) from exc
            provenance_store = request.app.state.provenance_store
            update_progress("persisting_provenance")
            if provenance_store is not None:
                with _TRACER.start_as_current_span(
                    "ingestion.provenance.screening_persistence"
                ) as span:
                    span.set_attribute("ingestion.provenance.run_id", ingestion_run_id)
                    span.set_attribute(
                        "ingestion.provenance.chunk_count",
                        len(ingestion.chunking.document.chunks),
                    )
                    try:
                        await provenance_store.persist_screened_document(
                            screened,
                            document_context,
                            image_results=image_screening_results,
                            image_vlm_results=image_vlm_results,
                            image_crops=ingestion.unrecognized_images,
                        )
                    except Exception as exc:
                        span.record_exception(exc)
                        span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                        for attribute, value in (
                            ("ingestion.provenance.http_status", getattr(exc, "http_status", None)),
                            (
                                "ingestion.provenance.supabase_error_code",
                                getattr(exc, "provider_error_code", None),
                            ),
                            (
                                "ingestion.provenance.supabase_request_id",
                                getattr(exc, "request_id", None),
                            ),
                        ):
                            if value is not None:
                                span.set_attribute(attribute, value)
                        _LOGGER.exception(
                            "Ingestion screening provenance persistence failed",
                            extra={
                                "ingestion_run_id": ingestion_run_id,
                                "document_id": ingestion.document_id,
                                "ingestion_chunk_count": len(
                                    ingestion.chunking.document.chunks
                                ),
                                "ingestion_image_count": len(
                                    ingestion.unrecognized_images
                                ),
                                "provenance_exception_type": type(exc).__name__,
                            },
                        )
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail={"code": "PROVENANCE_PERSISTENCE_FAILED"},
                        ) from exc
            document_blocked = screened.report.quarantined_document or any(
                result.decision == AdmissionDecision.REJECTED
                for result in screened.report.chunk_results
            )
            if document_blocked:
                blocked_chunks = [
                    {
                        "chunk_index": result.chunk_index,
                        "decision": result.decision.value,
                        "reason_codes": result.justification_codes,
                    }
                    for result in screened.report.chunk_results
                    if result.decision
                    in {AdmissionDecision.QUARANTINED, AdmissionDecision.REJECTED}
                ]
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={
                        "code": (
                            "DOCUMENT_QUARANTINED"
                            if screened.report.quarantined_document
                            else "CONTENT_REJECTED"
                        ),
                        "blocked_chunks": blocked_chunks,
                    },
                )
            update_progress("continuity_review")
            cpcr = await classify_page_continuity(
                ingestion,
                request.app.state.scaledown_client,
                screened,
            )
            if cpcr.outcome != "COMPLETED":
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "code": "CPCR_CLASSIFICATION_INCOMPLETE",
                        "failed_candidates": [
                            {
                                "candidate_id": result.candidate.candidate_id,
                                "error_type": result.classification_error,
                            }
                            for result in cpcr.candidates
                            if result.classification_status == "FAILED"
                        ],
                    },
                )
            revised = revise_chunks_after_cpcr(ingestion, cpcr, screened)
            update_progress("persisting_final_output")
            if provenance_store is not None:
                try:
                    await provenance_store.persist_cpcr_output(
                        revised,
                        cpcr,
                        ingestion_run_id=ingestion_run_id,
                        source_sha256=document_context.source_sha256,
                    )
                except Exception as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={"code": "CPCR_PROVENANCE_PERSISTENCE_FAILED"},
                    ) from exc
            update_progress("indexing_neo4j")
            with _TRACER.start_as_current_span("ingestion.neo4j_indexing") as span:
                span.set_attribute("db.system", "neo4j")
                span.set_attribute(
                    "ingestion.source_sha256", document_context.source_sha256
                )
                try:
                    write_counts = await graph_indexer.index(
                        document_context.source_sha256
                    )
                    for key, value in write_counts.items():
                        span.set_attribute(f"graph.write.{key}", value)
                except Exception as exc:
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                    _LOGGER.exception(
                        "Neo4j graph indexing failed after ingestion persistence",
                        extra={
                            "ingestion_run_id": ingestion_run_id,
                            "document_id": ingestion.document_id,
                        },
                    )
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={"code": "NEO4J_INDEXING_FAILED"},
                    ) from exc
            response = CPCRIngestionResponse(
                revised_chunks=revised.chunks,
                unrecognized_images=response_images,
                chunk_dispositions=tuple(
                    ChunkDisposition(
                        original_chunk_index=result.chunk_index,
                        decision=result.decision,
                        reason_codes=result.justification_codes,
                    )
                    for result in screened.report.chunk_results
                ),
            )
            state.chunk_count = len(revised.chunks)
            return _ProcessedPdf(
                response=response,
                document_id=ingestion.document_id,
            )
        except InvalidPdfError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except ParserWorkerTimeout as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="PDF parsing exceeded the configured 60-second limit",
            ) from exc
        except ParserWorkerError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Isolated PDF parser is unavailable or failed",
            ) from exc
        except ScaleDownTimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={"code": "SCALEDOWN_EXTRACT_TIMEOUT"},
            ) from exc
        except ScaleDownError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": "SCALEDOWN_EXTRACT_FAILED"},
            ) from exc
        finally:
            await file.close()

@app.get("/health/ready",summary="Check API readiness",description=("Checks whether the application can communicate with Neo4j ""and execute a lightweight readiness query."),tags=["Health"],
    responses={
        503: {
            "model": ErrorResponse,
            "description": (
                "The Neo4j dependency is unavailable or cannot be used."
            )
        },
        500: {
            "model": ErrorResponse,
            "description": "An unexpected internal application error occurred."
        },
    },response_description="Neo4j is available and the readiness query succeeded.",response_model=ReadinessResponse)
async def check_neo4j(db:DbConnect=Depends(get_db)):
    try:
        await db.verify_connection()
    except ConnectionError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Instance connection is not established."
                )from exc
    query:LiteralString="RETURN 'System is Ready' AS connection_test"
    try:
        records=await run_query(query=query,db_connection=db)
        return {"status": "ready", "test_value": records[0][0]}
    except ServiceUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neo4j server is unreachable or unavailable."
        )from exc
    except SessionExpired as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The database session has expired, often due to a connection problem."
            )from exc
    except ConnectionError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Instance connection is not established."
                    )from exc
    except AuthError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The required database dependency cannot be used because authentication failed. Also log this as a configuration/operational error"
            )from exc
    except DriverError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="driver or connectivity failure"
            )from exc
    except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unanticipated programming errors or failures not classified as dependency outages."
            )from exc
