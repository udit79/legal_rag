# Live API reference

[Documentation home](../../README.md#documentation) · [Quickstart](quickstart.md) · [Configuration](configuration.md)

These routes belong to the live backend at `http://127.0.0.1:8000`, not the sample API on port 3000. Start it using [Quickstart](quickstart.md#2-run-the-live-api). The running backend's [Swagger UI](http://127.0.0.1:8000/docs) and [OpenAPI schema](http://127.0.0.1:8000/openapi.json) define the response shapes. Examples below use Windows PowerShell, matching the setup guide.

| Method and route | Result |
| --- | --- |
| `GET /health` | Liveness of the API process. |
| `GET /health/ready` | Neo4j connectivity and a lightweight query. |
| `POST /ingestion` | One PDF as multipart `file`. Returns revised chunks, image crop records, and chunk dispositions after structural indexing. |
| `POST /ingestion/batch` | Repeated multipart `files` fields. Returns status, counts, and failure code per file rather than the full chunks. |
| `GET /ingestion/progress/{progress_id}` | Poll progress for a single upload started with an `X-Ingestion-Progress-ID` UUID. |
| `GET /graph?offset=0&limit=20` | Graph snapshot page. Follow `next_offset`; related nodes may appear outside the requested anchor page. |
| `POST /graph/search` | Fused text and image-derived results. Takes a query up to 2,000 characters and a result limit from 1 to 50. |
| `GET /visual-assets/{ingestion_run_id}/{page_number}/{source_block_id}?image_sha256=…` | Returns bytes for a hash-verified crop, using the reference from the API. |
| `GET /chat/documents` | Documents whose current Neo4j run matches fully ingested Supabase provenance. |
| `POST /chat` | Takes `message` and optional `conversation_id`, `doc_ids`, and `skill_hint`. Returns `answer`, `citations`, `doc_ids`, and `conversation_id`. |
| `POST /analysis` | Full admitted-document summary or risk review with explicit `doc_ids` and `kind`. Reuses saved results by default; optional `force_refresh: true` regenerates. Streams progress, then a result with coverage, detailed reviews, and cache status; see [Document analysis](document-analysis.md). |
| `GET /chat/conversations`, `POST /chat/conversations` | List or create conversations. |
| `GET`, `PATCH`, `DELETE /chat/conversations/{conversation_id}` | Load with history, rename with a `title`, or remove a conversation. |

## Upload a PDF

Save a one-page text PDF you created as `sample.pdf`. Example text: “Demo Vendor Policy. Vendors must notify the risk team within 24 hours of discovering an incident.” Use development services only.

```powershell
curl.exe -fsS -F "file=@sample.pdf;type=application/pdf" http://127.0.0.1:8000/ingestion
Invoke-RestMethod "http://127.0.0.1:8000/graph?limit=20"
```

The PDF limit is 50 MiB and 500 pages. Batch accepts up to 10 files, but the shared middleware also limits the **entire multipart request** to 51 MiB, including framing. A batch response can include both accepted and failed files; inspect each entry’s status.

For a single upload, set `X-Ingestion-Progress-ID` to your generated UUID and poll that UUID while the request runs. Progress is kept in process for up to one hour, so poll the same single-worker backend; stage percentages indicate milestones, not time remaining.

## Check retrieval and chat

These examples require a provisioned current corpus and compatible indexes; [upload alone is not sufficient](quickstart.md#3-enable-retrieval-and-chat).

```powershell
$searchBody = @{ query = 'vendor incident notification deadline'; limit = 5 } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/graph/search -Method Post -ContentType 'application/json' -Body $searchBody

Invoke-RestMethod http://127.0.0.1:8000/chat/documents

$chatBody = @{ message = 'How soon must vendors notify the risk team? Cite the policy.' } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType 'application/json' -Body $chatBody
```

The example chat request omits `doc_ids` and is intended for a one-document demo corpus. On a corpus with multiple PDFs, get the desired lowercase SHA-256 `doc_id` from `/chat/documents` and pass it as the only element of `doc_ids` to set scope. Sending the returned `conversation_id` continues the conversation. Supported skill hints are `risk_analysis` and `summarization`.

Check that the answer says “24 hours,” cites the actual first page, and that the source snippet supports the answer. The presence of a structured citation does not independently establish the answer’s correctness. For an image result, use its returned asset reference and preserve the distinction between OCR and an unverified visual description.

## Handle failed requests

| Signal | What to check |
| --- | --- |
| `400`, `413`, `415`, or `422` on upload | PDF validity, multipart field name, content type, size, and screening detail. Do not bypass screening for a rejected document. |
| `503 GRAPH_INDEXING_NOT_CONFIGURED` | Whether the backend loaded both Supabase REST settings and constructed the graph indexer. |
| `503 NEO4J_INDEXING_FAILED` | Structural schema permissions and configured database. Final provenance may already be stored; use the [recovery guidance](operations.md#recover-a-structural-indexing-failure). |
| `503` on search or chat | Start with provider settings, compatible online indexes, and chat checkpoint connection. Readiness alone is not enough. |
| `409` on chat | Check `/chat/documents` for eligible IDs. If a run was partially persisted, resolve its indexing state before retrying. |

Error `detail` may be a string or a structured object depending on the route. Keep server logs and request IDs when debugging, but redact credentials and document text before sharing.
