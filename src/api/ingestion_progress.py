from dataclasses import dataclass, replace
from time import monotonic
from typing import Literal


_PROGRESS_TTL_SECONDS = 60 * 60
_INGESTION_STAGES = (
    ("file_screening", "Checking PDF safety"),
    ("parsing_pdf", "Parsing PDF pages"),
    ("recovering_pages", "Recovering page text"),
    ("screening_images", "Screening document images"),
    ("chunking", "Building document chunks"),
    ("screening_chunks", "Screening document content"),
    ("persisting_provenance", "Saving screened content"),
    ("continuity_review", "Reviewing page continuity"),
    ("persisting_final_output", "Saving final ingestion results"),
    ("indexing_neo4j", "Indexing the Neo4j graph"),
)
_STAGE_DETAILS = {
    name: (index + 1, label)
    for index, (name, label) in enumerate(_INGESTION_STAGES)
}


@dataclass(frozen=True)
class IngestionProgress:
    progress_id: str
    status: Literal["processing", "succeeded", "failed"]
    stage: str
    message: str
    percent: int
    step: int
    total_steps: int
    error_code: str | None = None


class IngestionProgressStore:
    def __init__(self) -> None:
        self._records: dict[str, tuple[float, IngestionProgress]] = {}

    def start(self, progress_id: str) -> None:
        self._purge_expired()
        self._records[progress_id] = (
            monotonic() + _PROGRESS_TTL_SECONDS,
            IngestionProgress(
                progress_id=progress_id,
                status="processing",
                stage="file_screening",
                message="Checking PDF safety",
                percent=10,
                step=1,
                total_steps=len(_INGESTION_STAGES),
            ),
        )

    def update(self, progress_id: str, stage: str) -> None:
        stage_details = _STAGE_DETAILS.get(stage)
        if stage_details is None:
            raise ValueError(f"Unknown ingestion progress stage: {stage}")
        record = self._get_record(progress_id)
        if record is None or record.status != "processing":
            return
        step, message = stage_details
        if step < record.step:
            return
        percent = 10 + round(85 * (step - 1) / len(_INGESTION_STAGES))
        self._records[progress_id] = (
            monotonic() + _PROGRESS_TTL_SECONDS,
            replace(
                record,
                stage=stage,
                message=message,
                percent=percent,
                step=step,
            ),
        )

    def succeed(self, progress_id: str) -> None:
        record = self._get_record(progress_id)
        if record is None:
            return
        self._records[progress_id] = (
            monotonic() + _PROGRESS_TTL_SECONDS,
            replace(
                record,
                status="succeeded",
                stage="completed",
                message="Ingestion completed",
                percent=100,
                step=record.total_steps,
            ),
        )

    def fail(self, progress_id: str, error_code: str) -> None:
        record = self._get_record(progress_id)
        if record is None:
            return
        self._records[progress_id] = (
            monotonic() + _PROGRESS_TTL_SECONDS,
            replace(
                record,
                status="failed",
                message=f"Ingestion failed during: {record.message}",
                error_code=error_code,
            ),
        )

    def get(self, progress_id: str) -> IngestionProgress | None:
        self._purge_expired()
        stored = self._records.get(progress_id)
        if stored is None:
            return None
        self._records[progress_id] = (
            monotonic() + _PROGRESS_TTL_SECONDS,
            stored[1],
        )
        return stored[1]

    def _get_record(self, progress_id: str) -> IngestionProgress | None:
        self._purge_expired()
        stored = self._records.get(progress_id)
        return stored[1] if stored is not None else None

    def _purge_expired(self) -> None:
        now = monotonic()
        expired = [
            progress_id
            for progress_id, (expires_at, _) in self._records.items()
            if expires_at <= now
        ]
        for progress_id in expired:
            del self._records[progress_id]
