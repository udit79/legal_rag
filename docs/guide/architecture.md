# Architecture

[Documentation home](../../README.md#documentation) · [Configuration](configuration.md) · [API reference](api.md)

Graph RAG maintains two views of a document: an auditable ingestion record in Supabase and a current-document graph in Neo4j. The graph is optimized for retrieval, not a substitute for the source. The no-service frontend demo uses a separate path.

```mermaid
flowchart TD
    PDF[PDF upload] --> Screen[File screening]
    Screen --> Parse[Isolated parser worker]
    Parse --> Canonical[Canonical pages and blocks]
    Canonical --> Admit[OCR, chunk screening and continuity review]
    Admit --> Provenance[(Supabase provenance and private crops)]
    Provenance --> Structural[Read validated run and index structure]
    Structural --> Neo4j[(Neo4j)]
    Embedding[Explicit embedding job] --> Neo4j
    Visual[Separate visual knowledge indexing] --> Neo4j
    Neo4j --> Retrieval[Retrieval and scoped evidence tools]
    Provenance --> Retrieval
    Retrieval --> Chat[LangGraph chat with citations]
    Chat --> State[(Postgres checkpoints)]
```

## Ingest: PDF → canonical evidence

1. [The ingestion API](../../src/api/main.py) accepts a PDF, bounds the request, and coordinates screening and parsing. The API hosts the ClamAV scanner; PDF structure inspection and parsing run in the isolated [worker](../../src/ingestion/parser_worker/runner.py).
2. [The page router](../../src/ingestion/router.py) selects a native-text, layout, OCR, skip, or escalation route. Page-level failures remain explicit. Escalated pages can use ScaleDown recovery. Optional VLM descriptions are distinct from native extraction and image OCR.
3. [Chunking](../../src/ingestion/chunking.py) and [the ingestion pipeline](../../src/ingestion/pipeline.py) build provenance-bearing chunks, apply admission decisions, and classify cross-page continuations before finalizing chunks. The implementation calls this continuity step CPCR.
4. [The provenance store](../../src/ingestion/provenance/supabase_store.py) persists screened records and final output to Supabase. [The graph indexer](../../src/graph/ingestion_indexer.py) reads the persisted document and uses [the structural writer](../../src/graph/structural_writer.py) to write the current document/chunk graph. An indexing failure can leave persisted provenance even though the API returns an error; this is not a single cross-store transaction.

## Index: structure is not the same as embeddings

The normal upload path creates the structural corpus: document nodes, chunk nodes, and source/order relationships. Current-run and policy metadata identify the version that is queryable. Structural bootstrap also creates lexical index definitions. Vector creation and embedding are explicit operations; the upload does not embed fresh chunks. Semantic assertions and image-derived graph observations have separate contracts and writers. A PDF upload alone does not complete either of those pipelines.

## Retrieve and answer

[Retrieval](../../src/graph/retrieval.py) queries full-text or vector indexes, keeps current admissible evidence, and combines ranked lists using reciprocal rank fusion when hybrid search is selected. Search uses `retrieval_text`; quotes use `raw_text` with source coordinates. Multimodal search can surface private crop references or graph-derived visual observations when those are available. The API does not return public storage links for the crops.

[Document chat](../../src/graph/document_chat.py) uses a LangGraph loop with bounded search, graph, and page-context tools and returns an answer with structured citations. The server derives document scope from the conversation and corpus readiness. `risk_analysis` and `summarization` are optional skills within the same chat runtime. This retrieval scope is not per-user or tenant authorization.

## Evidence contract

Chat citations are filtered to the validated ingestion run. Repeated references to the same semantic quote are grouped, and multi-page chunks retain all source pages rather than claiming an exact page for the quote. Missing or unknown provenance is not marked verified. Answers with missing or unknown citation IDs are replaced with an insufficient-citation response; valid IDs alone do not prove that every claim is supported. A requested skill's instructions persist across model calls within the turn.

| Field or class | Meaning |
| --- | --- |
| Document SHA-256 and ingestion run | Identity of the source bytes and of a particular ingest execution. |
| Page, block, reading order, offsets | Where a chunk came from. Text offsets, when present, are Python Unicode character offsets into canonical source text; start is inclusive and end exclusive. |
| `raw_text` and `retrieval_text` | Source text for display/citation versus a derived search representation. Keep both and preserve the normalization mapping. |
| Native text / image OCR / image VLM | Distinct extraction methods. OCR is a transcription that may be imperfect; a generated visual description is an unverified observation, not a quotation. |
| Semantic support and disagreement | The semantic schema can preserve source-backed claims, verifier attestations, and competing relationships. “Supported by this source” is not a legal conclusion. |

The [chunk source model](../../src/ingestion/chunk_contracts.py) and [evidence model](../../src/graph/retrieval.py) define the field shapes. The [domain ontology](../../src/domain/ontology.py) and [visual graph schema](../../src/graph/visual_observations.py) define the graph models; this page describes the path used by the current API.
