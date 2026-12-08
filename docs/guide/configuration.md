# Configuration and compatibility

[Documentation home](../../README.md#documentation) · [Quickstart](quickstart.md) · [Operations](operations.md)

This is the environment-variable reference, not a second installation procedure. Use [Windows setup](../../setup.md) to create `.env` once and [Quickstart](quickstart.md#2-run-the-live-api) to start the configured app. Edit the existing `.env` when enabling features, then restart the backend. Some supported variables, including `SUPABASE_DATABASE_URL`, are absent from [`.env.example`](../../.env.example) and must be added explicitly. Keep credentials out of the frontend and source control.

## Live ingestion

| Settings | Notes |
| --- | --- |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | Use a dedicated database. Set the name explicitly: the client defaults to `neo4j` only if the variable is absent; an empty assignment is invalid. The database must already exist. The configured user needs permissions for the structural schema and graph writes. |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | Set both together. Required for live ingestion and private crop access; without them the server can start, but uploads return `GRAPH_INDEXING_NOT_CONFIGURED`. Apply [`supabase/setup.sql`](../../supabase/setup.sql) on a fresh project; do not rerun it blindly on an existing deployment. |
| `CLAMAV_BINARY`, `CLAMAV_DATABASE_DIRECTORY` | Run a scanner with current signatures. Windows x64 has a bundled scanner; on other hosts the code can use the OS-provided `clamscan`. The engine and signature database must be available for API startup. Keep screening enabled. |
| `PARSER_WORKER_IMAGE`, `DOCKER_EXECUTABLE` | Set the image reference to the tag you pulled/built. The latter defaults to `docker`. The API process launches a Linux worker; it does not use a separate HTTP service. See the [worker guide](../../docker/PARSER_WORKER.md). |
| `TESSERACT_LANG`, `TESSERACT_PSM` | Optional values passed to the parser container; select only language data installed in the image. |
| `SCALEDOWN_API_KEY` | Used when ScaleDown is needed for escalated page extraction or deferred continuity classification. A keyless text-only happy path does not imply every PDF is processable without the provider. |

## Retrieval, chat, and optional features

Scoped retrieval is opt-in: set `RAG_SCOPED_SEARCH_ENABLED=true` to filter vector candidates by document scope inside the index and retry underfilled scoped full-text/vector searches once with a wider shortlist. It defaults to `false`. Existing vector indexes must declare `source_sha256` as an additional property before enabling it; final document, ingestion-run, policy, and embedding-space checks remain in place.

| Feature | Settings and behavior |
| --- | --- |
| Embedding space | Set `EMBEDDING_PROVIDER` to `openai` or `voyage`, plus `EMBEDDING_MODEL`, numeric `EMBEDDING_DIMENSIONS`, and the corresponding `OPENAI_API_KEY` or `VOYAGE_API_KEY`. Provider, model, and dimensions define one embedding space. Keep the stored vectors and vector index in that same space. |
| Live graph search | The API creates its search clients only when the embedding trio is configured. This is true even though full-text matching is lexical. Confirm both text and vector indexes are online for hybrid search. See the [reference-corpus script caveat](quickstart.md#3-enable-retrieval-and-chat). |
| Chat persistence | Setting `SUPABASE_DATABASE_URL` enables chat initialization: complete embedding settings, `OPENAI_API_KEY`, and Supabase REST settings must also be present or startup fails. Leave it unset/empty for ingestion-only use. For chat, add a direct PostgreSQL URL or the Supabase **session** pooler URL (typically port 5432); do not use the transaction pooler. URL-encode reserved characters in the password. `SupaBase_pass` in the template is not this connection setting. |
| Chat model | `OPENAI_API_KEY` and working embeddings are required. `CHAT_MODEL` defaults to `gpt-4o-mini`; `CHAT_CONTEXT_WINDOW_TOKENS` defaults to `16000`. Voyage embeddings do not replace OpenAI as the current chat provider. |
| Visual descriptions | Set `IMAGE_VLM_PERSISTENCE_ENABLED=true`, `IMAGE_VLM_PROVIDER=openai`, `IMAGE_VLM_MODEL`, and `OPENAI_API_KEY`. Supabase provenance is required. This can send eligible document image crops to the configured OpenAI service; use approved inputs. |
| Telemetry | Set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` to an OTLP/HTTP trace endpoint such as `http://localhost:4318/v1/traces`. An empty value disables export. Treat trace access as internal. |
| Browser integration | `FRONTEND_ORIGINS` is a comma-separated allowlist. Defaults are `http://localhost:3000` and `http://127.0.0.1:3000`. A CORS allowlist is not authentication. |

## Compatibility matrix

| Surface | Current contract | Verification boundary |
| --- | --- | --- |
| Demo host | Separate FastAPI/PyMuPDF process; no Neo4j, Supabase, Docker, or ClamAV needed. The alternate Python 3.12 environment is for the demo only. | Historical demo checks are recorded in the dated audit; they do not verify the current documentation reader or full application. |
| Live API | Python `>=3.14,<3.15`; backend packages from [`pyproject.toml`](../../pyproject.toml) and [`uv.lock`](../../uv.lock) | The locked dependency selection was dry-run on Linux x64, not installed and exercised end to end. Windows x64 is the documented setup. The root install declares both ONNX Runtime CPU and GPU packages, so check wheel availability on the target platform before promising support. |
| Docker worker | Linux image with Docling and Tesseract; built with a separate worker lock | Full worker startup was not tested. The source build may be missing the ONNX Runtime dependency needed by its OCR default; on native Linux the container user may be unable to traverse the host temp mount. These are code-review findings, not observed runtime failures. Check the selected platform and image digest; native Apple Silicon compatibility is not established. |
| Graph storage/search | Neo4j only; repository setup calls for 2026.09+ and Cypher 25 `SEARCH` | Verify the chosen server supports the actual full-text and filtered vector query syntax. Basic Bolt connectivity alone is insufficient. |
| Provenance and images | Supabase REST, RPCs, and private Storage; Postgres connection for optional checkpoints | A bare Postgres instance is not a drop-in replacement for the provenance/storage layer. |
| Input and model providers | PDF inputs; OpenAI/Voyage embeddings, OpenAI chat/VLM, and ScaleDown for specific flows | Other MIME types, vector stores, model gateways, and self-hosted models are not currently advertised as supported. |

Use this guide and generated OpenAPI as the current operational reference.

The compatibility observations above include historical review findings. Commands and configuration were reconciled against the current source; no new installation or runtime checks were performed during this documentation update.
