"""Decode graph evidence in its persisted and older JSON forms."""

from __future__ import annotations

import json
from typing import Any


def decode_json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def decode_evidence_references(value: Any) -> list[dict[str, Any]]:
    """Accept Neo4j string arrays and already-decoded lists without guessing fields."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (tuple, list)):
        return [item for member in value if (item := decode_json_object(member)) is not None]
    return []


def semantic_evidence_spans(
    value: Any, current_runs: dict[str, str]
) -> list[tuple[list[dict[str, Any]], list[int], bool, bool]]:
    """Group duplicated per-block references to one quote and its actual scope.

    Existing writer records associate the same quote with all its chunk sources.
    Treat multiple pages as chunk-level coverage, not proof of exact page-level
    placement. Legacy references with unknown extraction mode aren't verified.
    """
    groups: dict[tuple[str, str, int, int, int, str], list[dict[str, Any]]] = {}
    for ref in decode_evidence_references(value):
        doc_id, run_id = ref.get("source_sha256"), ref.get("ingestion_run_id")
        if (not isinstance(doc_id, str) or not isinstance(run_id, str)
                or not run_id or current_runs.get(doc_id) != run_id):
            continue
        chunk_index, start, end = (ref.get(key) for key in ("chunk_index", "start_offset", "end_offset"))
        quote = ref.get("quote")
        if type(chunk_index) is not int or type(start) is not int or type(end) is not int:
            continue
        if (chunk_index < 0 or not 0 <= start < end
                or not isinstance(quote, str) or not quote.strip()
                or len(quote) != end - start):
            continue
        groups.setdefault((doc_id, run_id, chunk_index, start, end, quote), []).append(ref)

    spans = []
    for refs in groups.values():
        pages: set[int] = set()
        methods = []
        for ref in refs:
            page = ref.get("page_number")
            if type(page) is int and page > 0:
                pages.add(page)
            source = ref.get("source_provenance")
            if isinstance(source, dict):
                if (type(source.get("page_number")) is not int or source.get("page_number") != page
                        or source.get("block_id") != ref.get("block_id")):
                    methods.append(None)
                    continue
                methods.append(source.get("extraction_method"))
            else:
                methods.append(ref.get("extraction_method"))
        verified = bool(pages) and all(
            type(ref.get("page_number")) is int and ref["page_number"] > 0
            and isinstance(ref.get("block_id"), str) and bool(ref["block_id"])
            for ref in refs
        ) and all(method in ("NATIVE", "IMAGE_OCR") for method in methods)
        spans.append((refs, sorted(pages), verified, "IMAGE_VLM" in methods))
    return spans
