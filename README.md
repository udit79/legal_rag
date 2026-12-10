# CogniLex

CogniLex is a legal RAG application built on knowledge graphs. Ask questions about legal documents and trace the answers back to their source pages. It preserves document provenance through ingestion, indexes admitted content in Neo4j, and returns citations through a FastAPI backend.

## Project Demo
[![Watch the demo](https://img.youtube.com/vi/5b8blRHobQ8/hqdefault.jpg)](https://www.youtube.com/watch?v=5b8blRHobQ8)

Start with the [Quickstart](docs/guide/quickstart.md). Use [Windows setup](setup.md) to provision services, then [Configuration](docs/guide/configuration.md) and the [API reference](docs/guide/api.md) for live ingestion and chat. The app's **Docs** button opens these same files in the documentation reader.

**[Try the demo](docs/guide/quickstart.md#1-try-the-demo)** · **[Set up live ingestion](docs/guide/quickstart.md#2-run-the-live-api)** · **[Explore the architecture](docs/guide/architecture.md)** · **[API reference](docs/guide/api.md)**

> Graph RAG is a development prototype, not an authenticated service or a source of legal advice. Keep both local servers on loopback. Use public or synthetic documents for development and demos.

## What it does

- **Ingests PDFs with a traceable evidence trail.** Native text, layout parsing, and OCR feed a canonical document. Admitted chunks retain their source document, page, block, offsets, and ingestion run.
- **Searches text and image-derived evidence.** Neo4j supports full-text, vector, and hybrid retrieval. Image crops are stored privately; model-generated observations are labeled as unverified, not quoted as original evidence.
- **Answers questions with citations.** Document Q&A can scope a conversation to specific documents and return structured citations. Optional skills support summarization and risk analysis.

```mermaid
flowchart LR
    A[PDF] --> B[Screen and parse]
    B --> C[Canonical text, OCR and chunks]
    C --> D[(Supabase provenance)]
    D --> E[(Neo4j structural graph and indexes)]
    E --> F[Search and document Q&A]
    F --> G[Answers and source references]
```

## Run it locally

For a first live installation, follow [Windows setup](setup.md). For an already configured checkout, use the two-terminal commands in [Quickstart](docs/guide/quickstart.md#2-run-the-live-api) and select **Live API (required)** in the UI. For a service-free interface preview, use the separate [demo instructions](docs/guide/quickstart.md#1-try-the-demo).

**Indexing caveat:** Uploads write the structural graph, not embeddings. The bundled embedding-index script targets a fixed reference corpus and is not a fresh-corpus bootstrap. [See what works on a fresh setup](docs/guide/quickstart.md#3-enable-retrieval-and-chat).

## Documentation

| Guide | Start here for |
| --- | --- |
| [Quickstart](docs/guide/quickstart.md) | Daily startup, standalone demo, and first upload checks |
| [Architecture](docs/guide/architecture.md) | The ingestion, provenance, retrieval, and chat flows |
| [Configuration](docs/guide/configuration.md) | Services, environment variables, and compatibility |
| [API reference](docs/guide/api.md) | Routes, example requests, and error handling |
| [Full-document analysis](docs/guide/document-analysis.md) | Summary/risk workflow, coverage, progress, and limitations |
| [Operations and contributing](docs/guide/operations.md) | Troubleshooting, safe development checks, and testing changes |
| [Audit and roadmap](docs/repository-audit.md) | Known gaps and prioritized improvements |
| [Windows setup](setup.md) | One-time dependencies and service provisioning |

The [saved benchmark](artifacts/evaluation/phase3_ai_silver_report_final.md) is a provisional retrieval-only evaluation using AI-generated labels. It does not establish answer or citation correctness.

<details>
<summary>Repository layout</summary>

| Path | Contents |
| --- | --- |
| `src/api/` | FastAPI ingestion, graph, asset, and chat endpoints |
| `src/ingestion/` | Routing, parsing, chunking, continuity, and provenance |
| `src/graph/` | Corpus indexing, retrieval, evidence assembly, and chat |
| `frontend/` | Browser UI and local demo server |
| `docker/`, `supabase/` | Parser worker and fresh-database bootstrap |
| `scripts/`, `artifacts/` | Indexing and evaluation tools, reports, and development artifacts |

</details>
