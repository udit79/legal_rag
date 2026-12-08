# Full-document summaries and risk reviews

[Documentation home](../../README.md#documentation) · [Quickstart](quickstart.md) · [API reference](api.md)

**Summarize Document** and **Analyze Risks** use a dedicated coverage-driven workflow. They do not use top-k search or the current Q&A conversation. Ordinary chat remains retrieval-based.

## What is reviewed

The backend reads the latest validated, admitted corpus from Supabase and checks that its ingestion run and chunking policy match Neo4j. Every admitted chunk is visited. Verified graph connections can group related chunks for review; otherwise the workflow uses document order. Large chunks are partitioned without dropping characters; each segment retains its chunk offsets and all source pages. Mixed visual/text provenance remains explicit.

All-admitted-text coverage is not the same as reviewing every original PDF element. Rejected content, unreadable text, and images without admitted text are not processed by this workflow. A page with one admitted source is counted as a page with evidence, not as a completely extracted page. The coverage panel lists pages without admitted evidence and reports processed segments.

## Review flow

1. Resolve the selected document scope and freeze its current ingestion versions.
2. Read source-backed semantic connections and fingerprint the selected corpus, analysis kind, model/provider, graph plan, implementation, and skill prompt. If a completed result matches, recheck ingestion versions and return it without model calls.
3. On a cache miss, enumerate admitted chunks; split long text into lossless segments and bounded batches, grouping related chunks where possible. Review batches contain at most two segments as well as obeying the input byte budget, so many short segments cannot demand an unbounded output list.
4. Reuse validated cached segment reviews or ask the model to review every segment. Requests explicitly list the required IDs and prohibit renumbering. Each segment contains numbered passages covering its complete source text. Require exactly one valid review per segment and 1–3 distinct supporting passage IDs from that segment. The application copies those passages verbatim into `supporting_quotes`; the model never transcribes quoted text. Valid segment reviews are saved independently. Missing, duplicate, malformed, or invalid records are retried individually, at most twice after the initial batch attempt. Invented records are discarded, never assigned to a real segment. Truncated or unparseable batches also fall back to individual requests. A result is published only after every real segment has one validated review. The application adds a missing inline source marker; explicit references to other segments are rejected.
5. Synthesize each document's reviews in bounded stages, reconciling findings, controls, exceptions, and qualifications. Synthesis requests allow 8,192 output tokens, with intermediate results up to 16,000 UTF-8 bytes and final reports up to 48,000 bytes. Synthesis batches accept up to 64,000 serialized input bytes, with a 72,000-byte total prompt budget, so longer intermediate reports can be combined in the next stage. Segment review requests keep their separate 4,000-token output limit and smaller input budget. Citation failures and excessive length have separate diagnostics and a Markdown-specific retry. Reuse validated synthesis steps where available. Retain every original segment review separately.
6. If synthesis still fails validation, return all original validated segment reviews with an explicit **overview unavailable** notice. Do not publish the rejected synthesis or imply its findings were reconciled across the document. The per-document `coverage.documents[].synthesis.mode` is `segment_reviews` in this case, otherwise `synthesized`. Missing or invalid segment reviews still prevent completion.
7. Recheck current ingestion versions before publishing. A changed ingestion run prevents a successful result. Save the completed overview only when synthesis succeeded for every document; a fallback is not cached as a finished overview. Retained segment reviews and valid intermediate synthesis steps can be reused on a normal retry.

Risk reviews distinguish evidence, impact, assessment, and proposed mitigation. Processing every segment does not guarantee finding every risk. Passage selection and citation checks establish source linkage; they do not prove that a selected passage supports every generated inference. Source passages preserve PDF line breaks, spacing, and Unicode characters exactly, avoiding failures caused by model transcription differences.

## Using the interface

Select the documents in the document scope control, then choose **Summarize Document** or **Analyze Risks**. If no documents are selected, the current UI uses all ready documents. The panel reports segment-review progress followed by synthesis. Open **Coverage**, **Detailed review**, and **Supporting evidence** to inspect what was processed and its sources.

The overview is intentionally concise; the detailed review retains segment-level findings. Each selected document has its own synthesis so that smaller documents are not hidden by a combined answer.

If the combined overview is unavailable, the panel labels that condition and displays the full validated reviews. Click the ordinary **Summarize Document** or **Analyze Risks** action to retry synthesis using saved steps. **Regenerate analysis** deliberately bypasses saved steps as well.

Keep the page open. **Cancel review** aborts the request; retrying can reuse completed, validated review and synthesis steps. There is no background job queue: a retry still checks the current corpus and runs any missing steps. Results are stored separately from chat history.

The panel identifies saved answers and shows zero model calls on a complete cache hit. **Regenerate analysis** bypasses both cache layers for the displayed document scope and replaces the saved answer only after a successful fresh review. Summary and risk analysis have separate entries.

## Graph-assisted review

The planner reads up to 5,000 semantic relationships (`DEFINES`, `SATISFIES`, `EVALUATES`, `AFFECTS`, `SUPPORTS`, `INDICATED_BY`, `IN_SCOPE_OF`, and `OWNS`). It accepts connections only when both endpoints and the relationship have evidence from the current document run, with matching quotes, chunk offsets, page/block references, and native-text or OCR provenance. Old runs, unverifiable observations, and unmatched source quotes do not influence the plan.

Related chunks are placed together where the input budget permits. Every chunk remains in the review, including unconnected chunks. Graph relations guide order; they are not treated as proof that a control is satisfied or a risk is absent. If the graph cannot be read, analysis falls back to document order. Coverage includes the planning mode, connection count, and whether the graph query was capped.

Graph ordering does not guarantee fewer calls on a first run. Savings come from persistent answer and step reuse; the first uncached full-document review can still take substantially longer than Q&A.

## Persistent cache

The backend creates `.analysis-cache/analysis.sqlite3` automatically using Python's standard SQLite library. It survives backend restarts, is excluded from Git, and stores generated output and source evidence locally. No additional service or database migration is required.

Entries are reused only for the same selected document scope, ingestion versions, content/provenance, model/provider, analysis kind, prompt, implementation, and graph plan. Re-ingestion or changes to these inputs cause a cache miss. Changed document selection also creates a separate entry. Model aliases can change upstream without a local configuration change; use **Regenerate analysis** when a fresh model output is wanted.

Completed answers, individual segment reviews, and validated synthesis steps are cached separately. A bad segment does not prevent valid siblings from being saved for a later retry. Failed/incomplete analyses never become completed answers. Cached steps are validated again before reuse. A cache read/write failure falls back to normal generation, and the UI reports if a result could not be saved. Concurrent identical requests share one generation within a backend process; separate worker processes can still generate duplicates. Clearing this folder while the backend is stopped removes saved analyses and steps. There is no automatic expiry or eviction yet.

## API and configuration

`POST /analysis` accepts an explicit scope:

```json
{
  "kind": "summarization",
  "doc_ids": ["<lowercase PDF SHA-256>"]
}
```

Use `risk_analysis` for a risk review. Add `"force_refresh": true` to regenerate; it defaults to `false`. The response is newline-delimited JSON (`application/x-ndjson`): `progress` (including `checking_cache`) and `heartbeat` events followed by one `result`, or an `error`. HTTP 200 only means streaming began; clients must wait for a `result`. A disconnected or failed stream must not be treated as complete.

The result includes `answer`, `citations`, per-segment `sections`, per-document `coverage` (including synthesis mode), `analysis_version`, `model`, `cache` (`hit`, `stored`, and the original `created_at` on cache hits), and `execution` (`model_calls` and `reused_steps` for this request). `cache.reason: synthesis_incomplete` explains why a fallback report was not saved as a completed overview. The model-call counter counts application requests, not internal provider SDK retries. Results, progress, and errors also carry `trace_id` when tracing is active (otherwise `null`). It does not create or reuse a conversation ID. Missing pages have no inferred exclusion reason because the admitted-corpus reader does not supply one.

The workflow requires Supabase provenance and matching Neo4j document versions, including on cache hits. Generation requires `OPENAI_API_KEY`; a matching completed cached answer can be served without creating a model client. It uses `CHAT_MODEL` (default `gpt-4o-mini`), which must support JSON-object output. It does not need embeddings or chat checkpoint storage for its own execution. Existing backend startup configuration still applies; a configured but incomplete chat setup can prevent startup independently.

This implementation uses conservative UTF-8 byte budgets for source input, bounded model output, and hierarchical synthesis rather than truncating source text. Original segment notes and source references remain available even when a detail is omitted from the overview.

## Tracing the analysis

Use the existing **Traces** interface and [telemetry configuration](configuration.md). Readiness and corpus spans sit under the HTTP request; `analysis.run` covers the streamed workflow, with children for graph planning, cache identity/read/write, preparation, review batches and attempts, model calls, review validation, synthesis batches and attempts, synthesis validation, and the final ingestion-version check. Cancellation ends the run and in-flight spans; NDJSON heartbeat tasks retain the correct parent trace.

Spans record counts, model name, input/output byte sizes, provider token usage when returned, retries, cache hits, lock-wait time, synthesis level, fallback mode, and error types. Synthesis validation distinguishes `missing_citations`, `unknown_citations`, and `output_too_large`. Review validation failures identify unresolved evidence IDs in backend logs. Model prompts, source passages, generated answers, and API keys are not attached to these analysis spans. Trace IDs appear in the result panel and stream-error messages for lookup. Cache hits have no model spans. A successful fallback has `synthesis.fallback: true` on the run; its failed synthesis-validation spans remain visible.

## Validation status

Offline tests in `tests/test_document_analysis.py`, `tests/test_analysis_cache.py`, and `tests/test_analysis_tracing.py` cover lossless Unicode splitting, complete segment coverage, multi-document separation, missing pages, citation/passage validation, verbatim quotes from PDF text with unusual whitespace and Unicode, bounded segment recovery, hierarchical synthesis, final output budgets, labelled fallback reports, graph planning, persistent answer reuse, retry reuse, explicit refresh, cache corruption/failure, invalidation, version changes before publication, trace parenting, cache-hit traces, and cancellation. Tests and live verification have not been run as part of this change.
