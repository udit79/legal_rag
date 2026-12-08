# Operations and contributing

[Documentation home](../../README.md#documentation) · [Quickstart](quickstart.md) · [API reference](api.md)

## Troubleshoot by stage

| Symptom | First check |
| --- | --- |
| API process exits before serving requests | Resolve the first startup error. Verify ClamAV and signatures, Docker and the configured worker image, then backend configuration. Partial model, Supabase, or chat settings can fail startup. |
| `/health` works, `/health/ready` fails | Check Bolt URI, credentials, database name, network and selected Neo4j database. |
| Readiness works, upload fails | Check Supabase REST configuration and fresh-project bootstrap, then the upload’s error code or progress stage. If the document escalated to recovery or continuity classification, verify ScaleDown settings. |
| Upload succeeds, search is empty or fails | Confirm you are querying the same database, that the current run has eligible chunks, and that the matching vector and full-text indexes are online. A structural import does not embed the PDF. |
| Browser appears to work while live API is down | Select **Live API (required)** and inspect the backend directly. The default UI setting can fall back to a separate demo server. |
| Chat history does not load | Verify the checkpoint schema and `SUPABASE_DATABASE_URL`. Use a direct or session-pooled Postgres connection; URL-encode password characters when needed. |
| No traces appear | Confirm the OTLP HTTP receiver is running, the exporter URL includes `/v1/traces`, and the local service is selected. The documented local Jaeger setup stores traces in memory. |

## Recover a structural indexing failure

An upload can fail while its final Supabase output is already present. Check the ingestion run and the configured graph database before retrying the entire upload. The corpus CLI reads and validates existing persisted runs:

```powershell
uv run python -m src.graph.corpus_cli --help
uv run python -m src.graph.corpus_cli --manifest path/to/your-manifest.json
```

The manifest needs a `source_sha256s` array for documents in your Supabase project. The repository’s default manifest is for an existing reference corpus, not your new upload. The example command performs a dry-run: it reads Supabase but does not write Neo4j. Only after confirming a good run and the intended **disposable** graph target, use `--apply` for a deliberate structural import. Compare the imported run with the expected run; never clear a graph or rerun the Supabase bootstrap to fix a startup error.

## Develop and verify a change

1. Branch from the commit you are changing and write down the runtime/profile you are testing. Keep data, service keys, and unredacted traces outside Git.
2. Run the smallest test that exercises your change. Parser or chunking changes should cover offsets and source text, including a Unicode or multiline example. Retrieval changes should check document scope, current-run eligibility, and source preservation. Profile changes should verify that routes start with the claimed minimal configuration.
3. Reproduce the [demo](quickstart.md#1-try-the-demo) without credentials if you touch the frontend. For backend work, use a fresh isolated Supabase project and Neo4j database, then record liveness, readiness, upload and graph checks. Validate a chat citation against the actual PDF when testing full Q&A.
4. Keep dependency and environment changes synchronized: `pyproject.toml`, `uv.lock`, the worker requirements/lock when affected, and the setup docs. Do not claim cross-platform support without a real install and smoke test.
5. In the pull request, include an example input or fixture, changed interfaces, commands/results, and what was not tested. Regression tests under `tests/` cover citation handling, scoped retrieval retries, and documentation serving. Their presence is not evidence that they passed in your environment.

### Documentation reader

Open **Docs** in the frontend to browse the repository guides. Page titles come from each Markdown file's first heading; filenames remain visible on hover. The sidebar search matches both titles and paths. Local guide links stay inside the reader, while source-code and external references open a new tab. **On this page** follows your scroll position. Mermaid diagrams follow the selected theme and load their renderer from a CDN, so they require internet access.

After changing Python routes or documentation helpers, restart the frontend. Markdown content is read on request; reload its page to see edits. For JavaScript or stylesheet updates, refresh with **Ctrl+F5**. If the page list fails to load, inspect the frontend terminal and `http://127.0.0.1:3000/api/documentation`; the live backend is not required to read these docs.

### Retrieval smoke checks

On an explicitly selected development copy of the reference corpus, the repository’s smoke script reads Neo4j and writes local report artifacts. Vector and hybrid modes can call a configured embedding provider. Its guard requires the database name `rag`, and its dataset tooling targets provisional synthetic evaluation:

```powershell
uv run python scripts/retrieval_smoke.py --help
$reportPath = Join-Path $env:TEMP 'graph-rag-retrieval-smoke.json'
uv run python scripts/retrieval_smoke.py --strategy fulltext --output $reportPath
```

Use a writable report path on your OS. The script can also save per-strategy results under `artifacts/graph_retrieval_smoke/`; review them before committing. Inspect [the existing evaluation report](../../artifacts/evaluation/phase3_ai_silver_report_final.md) for dataset limits. Retrieval ranking metrics do not prove factual answer quality or calibrated abstention.

### Documentation conventions

- Put stable usage instructions in [this guide](../../README.md#documentation) and link to generated OpenAPI for schemas.
- Keep historical findings in the dated [engineering audit](../repository-audit.md); update the guides when application behavior changes. Use [`supabase/setup.sql`](../../supabase/setup.sql) for a fresh install.
- Label demo mode, integration prerequisites, and evaluation provenance explicitly. Prefer a short working command and its expected result over a feature claim.
