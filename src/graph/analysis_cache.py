"""Local persistent cache for validated analysis artifacts; never stores credentials."""
from __future__ import annotations

import hashlib
from dataclasses import asdict
import json
import logging
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from src.graph.analysis_tracing import analysis_span

_LOG = logging.getLogger(__name__)
DEFAULT_PATH = Path(__file__).resolve().parents[2] / '.analysis-cache' / 'analysis.sqlite3'


def fingerprint(value) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def analysis_identity(documents, kind, model, plans, provider):
    """Invalidate on source, provenance, planning, prompt, or implementation changes."""
    root = Path(__file__).parent
    sources = []
    for document in sorted(documents, key=lambda doc: doc.source_sha256):
        snapshot = asdict(document)
        snapshot['ingestion_created_at'] = document.ingestion_created_at.isoformat()
        sources.append(snapshot)
    code = ['document_analysis.py', 'analysis_graph.py', 'analysis_cache.py']
    files = [root / name for name in code] + [root / 'skills' / f'{kind}.md']
    return fingerprint({'documents': sources, 'kind': kind, 'model': model, 'plans': plans,
                        'provider': provider,
                        'implementation': [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]})


class AnalysisCache:
    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15)
        connection.execute('CREATE TABLE IF NOT EXISTS entries '
                           '(key TEXT PRIMARY KEY, payload TEXT NOT NULL, digest TEXT NOT NULL, created_at TEXT NOT NULL)')
        return connection

    def get(self, key: str):
        with analysis_span('analysis.cache.read', artifact='result' if key.endswith(':result') else 'step') as span:
            entry = self._get(key)
            span.set_attribute('cache.hit', entry is not None)
            return entry

    def _get(self, key: str):
        try:
            connection = self._connect()
            try:
                row = connection.execute('SELECT payload, digest, created_at FROM entries WHERE key=?', (key,)).fetchone()
            finally:
                connection.close()
            if not row or hashlib.sha256(row[0].encode('utf-8')).hexdigest() != row[1]:
                return None
            return {'value': json.loads(row[0]), 'created_at': row[2]}
        except (OSError, sqlite3.Error, ValueError):
            _LOG.warning('Analysis cache could not be read; continuing without cached data')
            return None

    def put(self, key: str, value) -> bool:
        with analysis_span('analysis.cache.write', artifact='result' if key.endswith(':result') else 'step') as span:
            stored = self._put(key, value)
            span.set_attribute('cache.stored', stored)
            return stored

    def _put(self, key: str, value) -> bool:
        payload = json.dumps(value, ensure_ascii=False)
        try:
            connection = self._connect()
            try:
                with connection:
                    connection.execute('INSERT OR REPLACE INTO entries VALUES (?, ?, ?, ?)', (
                        key, payload, hashlib.sha256(payload.encode('utf-8')).hexdigest(),
                        datetime.now(timezone.utc).isoformat(),
                    ))
            finally:
                connection.close()
            return True
        except (OSError, sqlite3.Error):
            _LOG.warning('Analysis cache could not be written; result remains available in this response')
            return False
