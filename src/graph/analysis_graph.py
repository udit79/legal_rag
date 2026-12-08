"""Use current source-backed semantic edges to plan review order, not to omit text."""
from __future__ import annotations

import logging

from src.graph.evidence_references import semantic_evidence_spans

_LOG = logging.getLogger(__name__)
_LIMIT = 5000
_RELATIONS = ['DEFINES', 'SATISFIES', 'EVALUATES', 'AFFECTS', 'SUPPORTS', 'INDICATED_BY', 'IN_SCOPE_OF', 'OWNS']
_QUERY = '''
MATCH (s:SEMANTIC_ENTITY)-[r]->(t:SEMANTIC_ENTITY)
WHERE type(r) IN $relations
  AND any(source IN coalesce(r.source_sha256s, []) WHERE source IN $doc_ids)
RETURN r.id AS id, type(r) AS relation,
       s.evidence_references AS source_refs, t.evidence_references AS target_refs,
       r.evidence_references AS relation_refs
ORDER BY r.id, type(r), s.id, t.id
LIMIT $limit
'''


def plans_from_rows(documents, rows):
    runs = {doc.source_sha256: doc.ingestion_run_id for doc in documents}
    chunks = {(doc.source_sha256, chunk.chunk_index): chunk for doc in documents for chunk in doc.chunks}
    plans = {doc.source_sha256: {'mode': 'document_order', 'edges': [], 'graph_truncated': len(rows) > _LIMIT}
             for doc in documents}

    def locations(refs):
        found = set()
        for references, _, verified, _ in semantic_evidence_spans(refs, runs):
            if not verified:
                continue
            ref = references[0]
            key = (ref['source_sha256'], ref['chunk_index'])
            chunk = chunks.get(key)
            if chunk is None or chunk.raw_text[ref['start_offset']:ref['end_offset']] != ref['quote']:
                continue
            if any(not any(source['page_number'] == item['page_number'] and source['block_id'] == item['block_id']
                           and source.get('extraction_method', 'NATIVE') ==
                           (item.get('source_provenance') or item).get('extraction_method')
                           for source in chunk.sources) for item in references):
                continue
            found.add(key)
        return found

    edges = {doc.source_sha256: set() for doc in documents}
    for row in rows[:_LIMIT]:
        if row.get('relation') not in _RELATIONS:
            continue
        source, target, support = (locations(row.get(key)) for key in ('source_refs', 'target_refs', 'relation_refs'))
        for doc_id in plans:
            if not any(doc == doc_id for doc, _ in support):
                continue
            indices = sorted({index for doc, index in source | target | support if doc == doc_id})
            if not any(doc == doc_id for doc, _ in source) or not any(doc == doc_id for doc, _ in target):
                continue
            # A bounded chain connects all supported chunks without a quadratic clique.
            edges[doc_id].update(zip(indices, indices[1:]))
    for doc_id, pairs in edges.items():
        plans[doc_id]['edges'] = [list(pair) for pair in sorted(pairs)]
        if pairs:
            plans[doc_id]['mode'] = 'source_backed_graph'
    return plans


async def load_graph_plans(db, documents):
    try:
        async with db.get_session() as session:
            result = await session.run(_QUERY, relations=_RELATIONS,
                                       doc_ids=[doc.source_sha256 for doc in documents], limit=_LIMIT + 1)
            return plans_from_rows(documents, await result.data())
    except Exception:
        _LOG.warning('Graph review planning unavailable; all admitted chunks will use document order')
        plans = plans_from_rows(documents, [])
        for plan in plans.values():
            plan['mode'] = 'graph_unavailable_document_order'
        return plans


def order_fragments(fragments, citations, document, plan):
    by_chunk = {chunk.id: chunk.chunk_index for chunk in document.chunks}
    grouped = {}
    for fragment in fragments:
        index = by_chunk[citations[fragment['evidence_id']]['source_reference']['chunk_id']]
        grouped.setdefault(index, []).append(fragment)
    neighbors = {index: set() for index in grouped}
    for left, right in plan.get('edges', []):
        if left in neighbors and right in neighbors:
            neighbors[left].add(right)
            neighbors[right].add(left)
    visited = set()
    ordered = []
    for seed in sorted(grouped):
        stack = [seed]
        while stack:
            index = stack.pop()
            if index in visited:
                continue
            visited.add(index)
            ordered.extend(grouped[index])
            stack.extend(sorted(neighbors[index] - visited, reverse=True))
    return ordered
