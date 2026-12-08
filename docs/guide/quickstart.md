# Quickstart

[Documentation home](../../README.md#documentation) · [Windows setup](../../setup.md) · [Configuration](configuration.md) · [API reference](api.md)

Use this page to start the app. **New live installation:** complete [Windows setup](../../setup.md) first; it owns dependency installation, service provisioning, and initial `.env` creation. **Already configured:** go to [Run the live API](#2-run-the-live-api). **UI preview only:** use the demo below.

All commands run from your checkout root in PowerShell, for example `D:\garph_rag`. Do not copy `.env.example` over an existing `.env` when restarting the app.

## 1. Try the demo

The standalone demo does not use Neo4j, Supabase, Docker, or ClamAV. With the project dependencies already installed, start just the frontend:

```powershell
uv run uvicorn server:app --app-dir frontend --host 127.0.0.1 --port 3000
```

For a **demo-only** environment, this alternative installs the UI host's dependencies without the full project environment:

```powershell
uv run --no-project --python 3.12 --with fastapi --with uvicorn --with pymupdf --with python-multipart --with markdown-it-py uvicorn server:app --app-dir frontend --host 127.0.0.1 --port 3000
```

Python 3.12 here applies only to the standalone demo; the live backend requires Python 3.14. Choose one frontend command, not both.

Open [the frontend](http://127.0.0.1:3000), select **Offline demo mode (search disabled)** in Settings, then choose **Open Existing Knowledge Graph**. The demo initializes from a bundled sample PDF when available and uses separate in-memory data. It does not verify live ingestion, retrieval, or document chat. Leave the demo's OpenAI key unset for keyless sample answers. Fonts and Mermaid diagrams can still require internet access.

## 2. Run the live API

Prerequisite: [Windows setup](../../setup.md) is complete, `.env` is configured, and Docker plus your selected services are available. You do not need to repeat provisioning or database bootstrap on each launch.

**Terminal 1 — backend:**

```powershell
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — frontend:**

```powershell
uv run uvicorn server:app --app-dir frontend --host 127.0.0.1 --port 3000
```

If the frontend is already running from the demo step, reuse that process. Open [the frontend](http://127.0.0.1:3000) and select **Live API (required)** in Settings, with API base URL `http://127.0.0.1:8000`. The separate **Live API** option allows demo fallback, so use **Live API (required)** when checking real backend behavior.

Check the stages in order:

1. Open [API liveness](http://127.0.0.1:8000/health), then [Neo4j readiness](http://127.0.0.1:8000/health/ready). Readiness does not validate Supabase persistence, indexes, or provider credentials.
2. Upload a small native-text PDF through the live UI, or use **POST /ingestion** in [backend Swagger](http://127.0.0.1:8000/docs). See [the upload example](api.md#upload-a-pdf).
3. Inspect [the graph](http://127.0.0.1:8000/graph?limit=20) for the document and admitted chunks. This verifies the structural path, not embeddings or chat.

The frontend's **Docs** button opens the written guides at [Documentation](http://127.0.0.1:3000/documentation). Its **API explorer** opens the frontend/demo Swagger on port 3000. Use **backend Swagger** on port 8000 for live ingestion, search, and chat routes.

Stop either process with **Ctrl+C**. Restart the backend after changing its `.env`; restart the frontend after changing its Python routes/helpers. See [Operations](operations.md) for failures and documentation refresh behavior.

## 3. Enable retrieval and chat

A successful upload is not a complete retrieval setup:

- **Structural browsing** works after ingestion without embeddings.
- **Live search** needs complete embedding settings and compatible online indexes containing eligible current evidence. Setting environment variables initializes clients; it does not populate those indexes.
- **Chat** also needs `SUPABASE_DATABASE_URL`, an OpenAI chat key, and a fully ingested corpus. Setting the database URL enables chat initialization and can prevent startup if its other requirements are missing.
- **Visual search** has a separate indexing workflow restricted to an isolated `NEO4J_TEST_DATABASE`; crop persistence alone does not build that index.

The bundled [embedding script](../../scripts/index_neo4j_embeddings.py) targets a fixed reference corpus: database `rag`, OpenAI `text-embedding-3-small`, 1,024 dimensions, and exactly 333 eligible current chunks. It is **not a general fresh-corpus indexing command**. A new corpus needs developer integration with [the reusable embedding functions](../../src/graph/embeddings.py), or an already provisioned compatible index. Do not disable the script's guards to make a different corpus pass.

Once the corpus and indexes are ready, use [Configuration](configuration.md#retrieval-chat-and-optional-features) to enable the features, restart the backend, and follow [the search/chat checks](api.md#check-retrieval-and-chat). Confirm that the returned source pages support the answer.
