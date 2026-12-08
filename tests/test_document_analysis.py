"""Offline coverage and failure-path tests; no databases or provider calls."""
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import json
import re
from types import SimpleNamespace as NS

import pytest

from src.graph.corpus_reader import CorpusChunk, CorpusDocument
from src.graph.document_analysis import (
    AnalysisError, DocumentAnalyzer, pack, prepare, split_text, validate_reviews,
    SynthesisValidationError, validate_synthesis,
)


def document(texts=('First clause.', 'Final exception: do not disclose.'), source='a' * 64):
    chunks = tuple(CorpusChunk(
        id=f'{source}-{index}', chunk_index=index, original_chunk_indices=(index,),
        raw_text=text, retrieval_text=text, chunk_sha256='b' * 64,
        sources=[{'page_number': index + 1, 'block_id': f'page-{index + 1}-block-0',
                  'block_reading_order': 0, 'block_type': 'TEXT', 'source_text_length': len(text),
                  'start_offset': 0, 'end_offset': len(text)}],
        retrieval_text_edits=[], admission_decisions=['ADMITTED'],
    ) for index, text in enumerate(texts))
    return CorpusDocument(source, 'c' * 64, len(texts) + 1, 'run-1', datetime.now(timezone.utc),
                          'chunk-v1', 'screen-v1', 'd' * 64, chunks)


class FakeClient:
    def __init__(self, broken=None):
        self.chat = NS(completions=NS(create=self.create))
        self.requests = []
        self.broken = broken

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        data = json.loads(kwargs['messages'][1]['content'])
        if kwargs.get('response_format'):
            reviews = [{'evidence_id': item['evidence_id'],
                        'markdown': f'Reviewed the source [{item["evidence_id"]}].',
                        'supporting_span_ids': [item['spans'][0]['id']]} for item in data]
            if self.broken == 'missing':
                reviews.pop()
            if self.broken == 'span':
                reviews[0]['supporting_span_ids'] = ['E999999:S999']
            content = json.dumps({'reviews': reviews})
        else:
            identifier = re.search(r'\[E\d+\]', data[0]).group()
            content = f'## Findings\n\nDocument review {identifier}.'
            if self.broken == 'citation':
                content = 'Invented reference [E999999].'
        return NS(choices=[NS(finish_reason='length' if self.broken == 'truncated' else 'stop',
                              message=NS(content=content))])


def collect(client, documents, kind='summarization'):
    async def run():
        return [event async for event in DocumentAnalyzer(client).events(documents, kind)]
    return asyncio.run(run())


def test_unicode_partition_is_lossless_and_bounded():
    text = 'Clause हिंदी 🧭\n' * 1000
    pieces = list(split_text(text))
    assert ''.join(piece for _, _, piece in pieces) == text
    assert pieces[0][0] == 0 and pieces[-1][1] == len(text)
    assert all(len(piece.encode('utf-8')) <= 2400 for _, _, piece in pieces)
    assert all(left[1] == right[0] for left, right in zip(pieces, pieces[1:]))


@pytest.mark.parametrize('kind', ['summarization', 'risk_analysis'])
def test_all_chunks_and_tail_segments_are_reviewed_without_retrieval(kind):
    source = document(('Beginning. ' * 700, 'Final exception: do not disclose.'))
    client = FakeClient()
    events = collect(client, (source,), kind)
    result = events[-1]
    assert result['type'] == 'result'
    assert result['coverage']['segments_reviewed'] == result['coverage']['segments_total'] > 2
    assert len(result['sections']) == len(result['citations'])
    sent = [item for request in client.requests if request.get('response_format')
            for item in json.loads(request['messages'][1]['content'])]
    assert ''.join(span['text'] for item in sent for span in item['spans']) == ''.join(chunk.raw_text for chunk in source.chunks)
    assert result['coverage']['documents'][0]['pages_without_admitted_evidence'] == [3]
    assert any('Final exception' in item['snippet'] for item in result['citations'])


def test_documents_are_synthesized_separately_and_keep_distinct_sources():
    result = collect(FakeClient(), (document(), document(source='e' * 64)))[-1]
    assert len(result['coverage']['documents']) == 2
    assert '## Document aaaaaaaaaaaa' in result['answer']
    assert '## Document eeeeeeeeeeee' in result['answer']
    assert len({item['id'] for item in result['citations']}) == len(result['citations'])


@pytest.mark.parametrize('broken', ['missing', 'span', 'truncated'])
def test_invalid_or_incomplete_model_outputs_never_publish_success(broken):
    with pytest.raises((AnalysisError, ValueError)):
        collect(FakeClient(broken), (document(),))


def test_multi_page_chunk_keeps_all_pages_and_chunk_offsets():
    original = document()
    chunk = replace(original.chunks[0], sources=original.chunks[0].sources + original.chunks[1].sources)
    _, citations = prepare((replace(original, chunks=(chunk,)),))
    citation = citations['E1']
    assert citation['page_numbers'] == [1, 2]
    assert citation['source_reference']['location'] == 'multi_page_chunk'
    assert citation['source_reference']['chunk_end_offset'] == len(chunk.raw_text)


def test_review_validation_rejects_duplicate_ids_even_when_count_matches():
    review = {'evidence_id': 'E1', 'markdown': 'Fact [E1]', 'supporting_span_ids': ['E1:S1']}
    with pytest.raises(AnalysisError):
        validate_reviews(json.dumps({'reviews': [review, review]}),
                         [fragment('E1', 'Fact'), fragment('E2', 'Other')])


def fragment(identifier, text):
    return {'evidence_id': identifier, 'spans': [{'id': f'{identifier}:S1', 'text': text}]}


@pytest.mark.parametrize('markdown', ['Fact.', 'Fact [ e1 ].', 'Fact [E1, E1].'])
def test_validated_segment_attribution_does_not_depend_on_model_marker_format(markdown):
    review = {'evidence_id': 'E1', 'markdown': markdown, 'supporting_span_ids': ['E1:S1']}
    result = validate_reviews(json.dumps({'reviews': [review]}), [fragment('E1', 'Fact')])
    assert '[E1]' in result[0].markdown
    assert set(re.findall(r'\[(E\d+)\]', result[0].markdown)) == {'E1'}


@pytest.mark.parametrize('markdown', ['Fact [E2].', 'Fact [E1, E2].', 'Fact [e1; e999].'])
def test_cross_segment_citations_still_fail(markdown):
    review = {'evidence_id': 'E1', 'markdown': markdown, 'supporting_span_ids': ['E1:S1']}
    with pytest.raises(AnalysisError, match='cites other evidence IDs'):
        validate_reviews(json.dumps({'reviews': [review]}), [fragment('E1', 'Fact')])


@pytest.mark.parametrize('ids', [['E1:S99'], ['E2:S1'], ['E1:S1', 'E1:S1']])
def test_missing_marker_does_not_bypass_source_selection_validation(ids):
    review = {'evidence_id': 'E1', 'markdown': 'Fact.', 'supporting_span_ids': ids}
    other = {'evidence_id': 'E2', 'markdown': 'Other.', 'supporting_span_ids': ['E2:S1']}
    with pytest.raises(AnalysisError, match='Segment E1 must select distinct supporting_span_ids'):
        validate_reviews(json.dumps({'reviews': [review, other]}),
                         [fragment('E1', 'Fact'), fragment('E2', 'Other')])


def test_model_cannot_supply_its_own_quoted_text():
    review = {'evidence_id': 'E1', 'markdown': 'Fact.', 'supporting_span_ids': ['E1:S1'],
              'supporting_quotes': ['A fabricated quote']}
    with pytest.raises(AnalysisError, match='invalid review schema'):
        validate_reviews(json.dumps({'reviews': [review]}), [fragment('E1', 'Fact')])


class PartialBatchClient(FakeClient):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    async def create(self, **kwargs):
        response = await super().create(**kwargs)
        data = json.loads(kwargs['messages'][1]['content'])
        if not kwargs.get('response_format') or len(data) == 1:
            return response
        choice = response.choices[0]
        reviews = json.loads(choice.message.content)['reviews']
        if self.failure == 'omitted':
            reviews.pop(0)
        elif self.failure == 'duplicate':
            reviews.append(dict(reviews[0]))
        elif self.failure == 'invented':
            reviews[0]['evidence_id'] = 'E999999'
        elif self.failure == 'malformed_peer':
            reviews[0]['supporting_span_ids'] = 123
        elif self.failure == 'invalid_span':
            reviews[0]['supporting_span_ids'] = ['E999999:S1']
        elif self.failure == 'reordered':
            reviews.reverse()
        elif self.failure == 'extra':
            reviews.append(dict(reviews[0], evidence_id='E999999'))
        elif self.failure == 'truncated':
            choice.finish_reason = 'length'
        choice.message.content = json.dumps({'reviews': reviews})
        if self.failure == 'invalid_json':
            choice.message.content = '{"reviews": ['
        return response


@pytest.mark.parametrize('kind', ['summarization', 'risk_analysis'])
@pytest.mark.parametrize('failure', ['omitted', 'duplicate', 'invented', 'malformed_peer', 'invalid_span'])
def test_only_unresolved_segment_is_retried_and_coverage_remains_complete(kind, failure):
    client = PartialBatchClient(failure)
    result = collect(client, (document(),), kind)[-1]
    requests = [json.loads(item['messages'][1]['content']) for item in client.requests
                if item.get('response_format')]
    assert [[item['evidence_id'] for item in batch] for batch in requests] == [['E1', 'E2'], ['E1']]
    assert [item['evidence_id'] for item in result['sections']] == ['E1', 'E2']
    assert result['coverage']['segments_total'] == result['coverage']['segments_reviewed'] == 2


@pytest.mark.parametrize('failure', ['reordered', 'extra'])
def test_complete_valid_reviews_are_ordered_and_unknown_extras_are_not_published(failure):
    client = PartialBatchClient(failure)
    result = collect(client, (document(),))[-1]
    assert sum(bool(item.get('response_format')) for item in client.requests) == 1
    assert [item['evidence_id'] for item in result['sections']] == ['E1', 'E2']


@pytest.mark.parametrize('failure', ['truncated', 'invalid_json'])
def test_unusable_batch_response_recovers_with_single_segment_requests(failure):
    client = PartialBatchClient(failure)
    result = collect(client, (document(),))[-1]
    requests = [json.loads(item['messages'][1]['content']) for item in client.requests
                if item.get('response_format')]
    assert [[item['evidence_id'] for item in batch] for batch in requests] == [['E1', 'E2'], ['E1'], ['E2']]
    assert result['coverage']['segments_reviewed'] == 2


def test_many_short_segments_are_batched_with_an_output_count_limit():
    client = FakeClient()
    result = collect(client, (document(tuple(f'Clause {index}.' for index in range(21))),))[-1]
    requests = [json.loads(item['messages'][1]['content']) for item in client.requests
                if item.get('response_format')]
    assert all(len(batch) <= 2 for batch in requests)
    assert result['coverage']['segments_reviewed'] == 21


def test_persistent_omission_has_a_bounded_retry_limit_and_names_unresolved_id():
    client = FakeClient('missing')
    with pytest.raises(AnalysisError, match='after bounded recovery: E2'):
        collect(client, (document(),))
    assert len(client.requests) == 3  # Initial batch, then at most two attempts for E2.


def test_whitespace_only_source_selection_is_not_supporting_evidence():
    review = {'evidence_id': 'E1', 'markdown': 'Fact.', 'supporting_span_ids': ['E1:S1']}
    with pytest.raises(AnalysisError, match='nonblank text'):
        validate_reviews(json.dumps({'reviews': [review]}), [fragment('E1', '\n\t  ')])


def test_application_added_citation_fits_output_validation():
    review = {'evidence_id': 'E1', 'markdown': 'x' * 2400, 'supporting_span_ids': ['E1:S1']}
    result = validate_reviews(json.dumps({'reviews': [review]}), [fragment('E1', 'Fact')])
    assert result[0].markdown.endswith('**Source:** [E1]')


@pytest.mark.parametrize('kind', ['summarization', 'risk_analysis'])
def test_source_selection_preserves_pdf_whitespace_and_unicode_without_model_copying(kind):
    original = 'Audit\r\n  findings:\u00a0“Safe-to-Host”\tcertificate.\nहिंदी ﬁle 🧭. ' * 90
    client = FakeClient()
    result = collect(client, (document((original,)),), kind)[-1]
    sent = [item for request in client.requests if request.get('response_format')
            for item in json.loads(request['messages'][1]['content'])]
    assert ''.join(span['text'] for item in sent for span in item['spans']) == original
    assert all(len(span['text'].encode('utf-8')) <= 600 for item in sent for span in item['spans'])
    spans = {item['evidence_id']: item['spans'] for item in sent}
    for section in result['sections']:
        assert section['supporting_quotes'] == [spans[section['evidence_id']][0]['text']]
        assert section['supporting_quotes'][0] in original


def test_large_review_sets_use_multiple_synthesis_levels():
    client = FakeClient()
    reports = [('Details. ' * 240) + f' [E{index}]' for index in range(60)]
    text = asyncio.run(DocumentAnalyzer(client).synthesize(reports, 'summarization', 'Summarize.'))
    assert len(client.requests) > 1
    assert '[E' in text
    assert all(len(request['messages'][1]['content'].encode('utf-8')) <= 64000
               for request in client.requests)
    assert all(request['max_tokens'] == 8192 for request in client.requests)


@pytest.mark.parametrize('text,reason', [('Uncited finding.', 'missing_citations'),
                                       ('Wrong source [E99].', 'unknown_citations'),
                                       ('x' * 2801 + ' [E1]', 'output_too_large')])
def test_synthesis_validation_identifies_the_actual_failure(text, reason):
    with pytest.raises(SynthesisValidationError) as error:
        validate_synthesis(text, {'E1'}, 2800)
    assert error.value.reason == reason


class SynthesisOutputClient(FakeClient):
    def __init__(self, outputs):
        super().__init__()
        self.outputs = iter(outputs)

    async def create(self, **kwargs):
        result = await super().create(**kwargs)
        if not kwargs.get('response_format'):
            result.choices[0].message.content = next(self.outputs)
        return result


def test_final_synthesis_accepts_cited_output_above_intermediate_budget():
    answer = 'Supported finding. ' * 1100 + '[E1]'
    client = SynthesisOutputClient([answer])
    analyzer = DocumentAnalyzer(client)
    assert asyncio.run(analyzer.synthesize(['Source review [E1]'], 'summarization', 'Summarize.')) == answer
    assert analyzer.synthesis_status == {'mode': 'synthesized'}
    assert len(client.requests) == 1


def test_larger_intermediate_outputs_fit_the_next_synthesis_stage():
    class LargeIntermediateClient(FakeClient):
        async def create(self, **kwargs):
            result = await super().create(**kwargs)
            marker = re.search(r'\[E\d+\]', result.choices[0].message.content).group()
            result.choices[0].message.content = 'Supported finding. ' * 500 + marker
            return result
    client = LargeIntermediateClient()
    analyzer = DocumentAnalyzer(client)
    reports = [('Details. ' * 240) + f' [E{index}]' for index in range(60)]
    result = asyncio.run(analyzer.synthesize(reports, 'risk_analysis', 'Assess risks.'))
    assert analyzer.synthesis_status['mode'] == 'synthesized'
    assert '[E' in result
    assert len(client.requests) > 1
    assert len(client.requests[-1]['messages'][1]['content'].encode('utf-8')) > 11000
    assert all(len(request['messages'][1]['content'].encode('utf-8')) <= 64000 for request in client.requests)


def test_segment_reviews_keep_their_separate_generation_limit():
    client = FakeClient()
    collect(client, (document(),))
    assert all(request['max_tokens'] == (4000 if request.get('response_format') else 8192)
               for request in client.requests)


def test_synthesis_retry_is_markdown_specific_and_retains_citations():
    client = SynthesisOutputClient(['Missing citation.', 'Corrected finding [E1].'])
    analyzer = DocumentAnalyzer(client)
    answer = asyncio.run(analyzer.synthesize(['Source review [E1]'], 'summarization', 'Summarize.'))
    assert answer == 'Corrected finding [E1].'
    instruction = client.requests[-1]['messages'][0]['content']
    assert 'explicit [E#] citations' in instruction
    assert 'Do not return JSON' in instruction
    assert 'no inline citation markers' not in instruction


@pytest.mark.parametrize('kind', ['summarization', 'risk_analysis'])
def test_failed_synthesis_returns_labelled_validated_reviews_without_invented_output(kind):
    result = collect(FakeClient('citation'), (document(),), kind)[-1]
    assert result['type'] == 'result'
    assert result['coverage']['documents'][0]['synthesis'] == {'mode': 'segment_reviews', 'reason': 'unknown_citations'}
    assert 'A combined overview could not be validated' in result['answer']
    assert 'E999999' not in result['answer']
    assert all(section['markdown'] in result['answer'] for section in result['sections'])
    assert result['coverage']['segments_reviewed'] == result['coverage']['segments_total']


def test_intermediate_failure_preserves_all_original_reviews():
    reports = [('Finding. ' * 240) + f' [E{index}]' for index in range(60)]
    analyzer = DocumentAnalyzer(FakeClient('citation'))
    answer = asyncio.run(analyzer.synthesize(reports, 'risk_analysis', 'Assess risks.'))
    assert all(report in answer for report in reports)
    assert analyzer.synthesis_status['mode'] == 'segment_reviews'


def test_pack_never_silently_discards_oversized_items():
    with pytest.raises(AnalysisError):
        pack(['x' * 8000])


@pytest.mark.parametrize('change_version', [False, True])
def test_analysis_api_stream_and_final_snapshot_check(monkeypatch, change_version, tmp_path):
    import openai
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import chat
    from src.graph.analysis_cache import AnalysisCache

    original = document()
    calls = 0

    async def ready(*args):
        nonlocal calls
        calls += 1
        return ({'doc_id': original.source_sha256,
                 'ingestion_run_id': 'run-2' if change_version and calls > 1 else 'run-1',
                 'chunking_policy_version': 'chunk-v1'},)

    async def read(ids):
        assert ids == [original.source_sha256]
        return (original,)

    monkeypatch.setenv('OPENAI_API_KEY', 'fake-key')
    monkeypatch.setattr(chat, '_ready', ready)
    monkeypatch.setattr(openai, 'AsyncOpenAI', lambda **kwargs: FakeClient())
    app = FastAPI()
    app.state.analysis_cache = AnalysisCache(tmp_path / 'analysis.sqlite3')
    app.state.chat_corpus_reader = NS(read=read)
    app.include_router(chat.router)
    with TestClient(app) as client:
        response = client.post('/analysis', json={'kind': 'risk_analysis', 'doc_ids': [original.source_sha256]})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]['type'] == ('error' if change_version else 'result')
    assert any(item['type'] == 'progress' for item in events)
    if change_version:
        assert not any(item['type'] == 'result' for item in events)
