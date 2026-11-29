"""
Module: brownfield/job_manager.py
Purpose: Standalone asynchronous job queue & SSE event emitter for Brownfield
         Composite Plan & L-Section sheet generation.
Standards: RDSO / Indian Railways BG
"""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Optional

from .brownfield_models import BrownfieldJobRecord, BrownfieldSheetItem, JobStatus
from utils.logger import get_logger

logger = get_logger("BrownfieldJobManager")


class BrownfieldJobManager:
    """Concurrency-limited background worker pool with SSE subscriber streaming."""

    def __init__(self, max_concurrent_workers: int = 4) -> None:
        self.jobs: dict[str, BrownfieldJobRecord] = {}
        self.semaphore = asyncio.Semaphore(max_concurrent_workers)
        self.max_concurrent_workers = max_concurrent_workers

    def create_job(self, version_id: str, brownfield_scope: str = "doubling") -> BrownfieldJobRecord:
        job_id = f"bf_job_{uuid.uuid4().hex[:10]}"
        job = BrownfieldJobRecord(job_id=job_id, version_id=version_id, brownfield_scope=brownfield_scope)
        self.jobs[job_id] = job
        logger.info("Created Brownfield job %s (scope=%s) for version_id=%s", job_id, brownfield_scope, version_id)
        return job

    def get_job(self, job_id: str) -> Optional[BrownfieldJobRecord]:
        return self.jobs.get(job_id)

    def emit_event(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        job.updated_at = time.time()
        if "progress_percent" in payload:
            job.progress_percent = int(payload["progress_percent"])
        if "status" in payload:
            job.status = JobStatus(payload["status"])
        if "error" in payload:
            job.error = str(payload["error"])

        event = {"event": event_type, "job_id": job_id, **payload}
        for q in list(job.subscribers):
            try:
                q.put_nowait(event)
            except Exception as err:
                logger.warning("Failed pushing SSE event for job %s: %s", job_id, err)

    def add_sheet(self, job_id: str, sheet: BrownfieldSheetItem) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        job.sheets.append(sheet)
        self.emit_event(job_id, "sheet", sheet.model_dump())

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(f"Brownfield job '{job_id}' not found")
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        job.subscribers.append(queue)
        return queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        job = self.jobs.get(job_id)
        if job and queue in job.subscribers:
            job.subscribers.remove(queue)


brownfield_job_manager = BrownfieldJobManager()
