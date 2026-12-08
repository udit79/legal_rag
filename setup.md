# Windows setup

[Documentation home](README.md#documentation) · [Quickstart](docs/guide/quickstart.md) · [Configuration](docs/guide/configuration.md)

Use this guide **once for a new Windows checkout** to install dependencies and provision the services used by live ingestion. If this checkout is already configured, go straight to [Quickstart](docs/guide/quickstart.md#2-run-the-live-api). To explore only the interface, use the [standalone demo](docs/guide/quickstart.md#1-try-the-demo); it does not need these services.

Run the commands below in PowerShell from the repository root. Keep an existing `.env` and service data when updating the project.

## 1. Install prerequisites and project dependencies

- Windows 10/11 with PowerShell and Git.
- Python 3.14 and `uv`, matching the root project's `>=3.14,<3.15` requirement.
- Docker Desktop running Linux containers.
- A dedicated Neo4j database supporting this repository's Cypher 25 full-text and vector `SEARCH` queries. The documented baseline is Neo4j 2026.09+; verify the query features on the selected server.
- A Supabase project for ingestion provenance and private image storage.

For a new clone:

```powershell
git clone https://github.com/udit79/legal_rag.git
cd legal_rag
```

For an existing clone, open its root directory instead (for example, `D:\garph_rag`). Install the locked project dependencies:

```powershell
uv sync --locked
```

Create `.env` only if it is missing, then edit it:

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
notepad .env
```

## 2. Prepare the parser worker

Start Docker Desktop and check `docker info`. Follow the [parser worker guide](docker/PARSER_WORKER.md) to pull the configured image or build it from source, and set `PARSER_WORKER_IMAGE` in `.env` to that image.

The API starts and manages the worker. Do not launch a separate parser container manually. Keep Docker Desktop running while the backend is in use. Worker limits, language options, and build instructions are maintained in that guide.

## 3. Prepare ClamAV

Follow [ClamAV setup](tools/clamav/README.md) to create its signature database, run FreshClam, and set `CLAMAV_BINARY` and `CLAMAV_DATABASE_DIRECTORY` in `.env`. Adjust the example paths to your checkout. The bundled Windows scanner cannot scan without signatures; startup checks must succeed before ingestion can run.

## 4. Provision Supabase

1. Create a dedicated Supabase project and save its database password.
2. Run [`supabase/setup.sql`](supabase/setup.sql) once in its SQL editor for a **fresh project**. This bootstraps provenance, private image storage, persistence RPCs, and checkpoint schema. Do not rerun the full bootstrap on an existing application database.
3. Copy the project URL and service-role key into the backend `.env`:

```ini
SUPABASE_URL=https://YOUR_PROJECT_REF.supabase.co
SUPABASE_SERVICE_ROLE_KEY=YOUR_SERVICE_ROLE_KEY
```

These two settings are required together for live ingestion. The service-role key belongs only in the backend.

**Leave `SUPABASE_DATABASE_URL` unset or empty for an initial ingestion-only setup.** Setting it enables chat initialization, which also requires complete embedding settings and an OpenAI key. When enabling chat later, use the direct PostgreSQL connection or session pooler, as described in [Configuration](docs/guide/configuration.md#retrieval-chat-and-optional-features). The database password alone is not a replacement for that connection URL.

## 5. Provision Neo4j

Create or select the development database before starting the API. Configure its actual URI, username, password, and database name:

```ini
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=YOUR_NEO4J_PASSWORD
NEO4J_DATABASE=neo4j
```

These are local connection examples. For a hosted database, use the provider's URI (often `neo4j+s://...`) and database name. An empty `NEO4J_DATABASE` is invalid; use `rag` only if that database actually exists.

A successful upload writes the document and chunk structure to Neo4j. It does **not** generate embeddings or populate a vector index. See [retrieval and chat prerequisites](docs/guide/quickstart.md#3-enable-retrieval-and-chat) before enabling search or Q&A. A manual corpus import is not part of normal first-time setup; recovery instructions live in [Operations](docs/guide/operations.md#recover-a-structural-indexing-failure).

## 6. Choose the initial feature configuration

For the first structural upload, configure Neo4j, Supabase REST, ClamAV, and the parser image as above. Leave `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, and `SUPABASE_DATABASE_URL` empty unless you already have a compatible retrieval corpus and want to enable chat. Keep visual descriptions disabled unless you intend to use that provider.

`SCALEDOWN_API_KEY` is needed for PDFs that require provider-backed page recovery or continuity classification. Start with a small native-text PDF for the first check. The complete settings and feature dependencies are maintained in [Configuration](docs/guide/configuration.md); use that page when adding embeddings, chat, visual descriptions, or scoped retrieval.

## 7. Optional tracing

If you do not want tracing, set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=` in `.env`. The template points at local Jaeger, so leaving its default requires an OTLP receiver on that address.

To use the documented Jaeger container:

```powershell
docker pull jaegertracing/jaeger:2.23.0
docker run -d --name graph-rag-jaeger --restart unless-stopped `
  -p 127.0.0.1:16686:16686 -p 127.0.0.1:4317:4317 -p 127.0.0.1:4318:4318 `
  jaegertracing/jaeger:2.23.0
```

If you already created this container, use `docker start graph-rag-jaeger` instead of creating it again. Set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4318/v1/traces` and open [Jaeger](http://localhost:16686), or select **Traces** in the app. Select service `graph_rag.api`. This setup stores traces in memory; restarting Jaeger loses them.

## 8. Start and verify

Continue with [Quickstart: run the live API](docs/guide/quickstart.md#2-run-the-live-api) for the two terminal commands, UI mode, and first upload checks. That is the single startup procedure for a configured checkout.

If startup or ingestion fails, use [Operations](docs/guide/operations.md#troubleshoot-by-stage). A healthy API or successful structural upload alone does not establish that retrieval, chat, or citations work.
