"""In-memory hybrid sync-wait + async job store for long-running xAI requests."""

from __future__ import annotations

import asyncio
import logging
import math
import secrets
import time
from collections.abc import Callable, Coroutine
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Literal

from x_search_mcp.config import DEFAULT_JOB_TTL_SECS, DEFAULT_MAX_JOBS
from x_search_mcp.errors import UpstreamAPIError, ValidationError

logger = logging.getLogger(__name__)

JobOperation = Literal["x_search", "x_read_thread"]
JobStatus = Literal["running", "completed", "failed"]


@dataclass
class ProgressUpdate:
    """Live progress snapshot updated by streaming upstream events."""

    message: str
    searches_started: int | None = None


ProgressCallback = Callable[[ProgressUpdate], None]


@dataclass
class SearchJob:
    """Tracks one in-flight or recently completed upstream xAI request."""

    job_id: str
    operation: JobOperation
    created_at: float
    status: JobStatus = "running"
    finished_at: float | None = None
    progress: str = "Starting upstream xAI request..."
    searches_started: int = 0
    result: dict[str, Any] | None = None
    error: Exception | None = None
    handed_off: bool = False
    task: asyncio.Task[None] | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def running_payload(self, now: float) -> dict[str, Any]:
        return {
            "status": "running",
            "job_id": self.job_id,
            "operation": self.operation,
            "elapsed_secs": round(max(0.0, now - self.created_at), 1),
            "searches_started": self.searches_started,
            "progress": self.progress,
            "next": (
                f"Still running on xAI. Call x_search_result(job_id={self.job_id!r}) "
                "to wait for and retrieve the final result."
            ),
        }


class SearchJobStore:
    """In-process TTL store backing hybrid sync-wait + async handoff.

    Behavior invariants:
    - Fast calls that finish within ``wait_secs`` return their final result directly
      in one round trip and are removed immediately (zero extra turns, zero bloat).
    - If a caller disconnects (``CancelledError``) during the initial ``x_search`` wait
      *before* receiving a ``job_id``, the background task is cancelled and removed.
    - Once ``wait_secs`` expires and a ``job_id`` is handed back, the upstream task
      keeps running independently; disconnecting during ``x_search_result`` does not
      cancel the job so the caller can poll again.
    - Completed and failed jobs are retained for ``ttl_secs`` so duplicate polls of
      ``x_search_result(job_id)`` stay idempotent.
    """

    def __init__(
        self,
        *,
        ttl_secs: float = DEFAULT_JOB_TTL_SECS,
        max_jobs: int = DEFAULT_MAX_JOBS,
        max_running_jobs: int | None = None,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(ttl_secs) or ttl_secs <= 0:
            raise ValueError("ttl_secs must be a finite number greater than zero.")
        if max_jobs < 1:
            raise ValueError("max_jobs must be at least 1.")
        if max_running_jobs is not None and max_running_jobs < 1:
            raise ValueError("max_running_jobs must be at least 1.")
        self._ttl_secs = float(ttl_secs)
        self._max_jobs = int(max_jobs)
        self._max_running_jobs = (
            min(int(max_running_jobs), self._max_jobs)
            if max_running_jobs is not None
            else self._max_jobs
        )
        self._clock = monotonic_clock
        self._jobs: dict[str, SearchJob] = {}
        self._closing = False

    @property
    def active_count(self) -> int:
        return sum(1 for job in self._jobs.values() if job.status == "running")

    def get(self, job_id: str) -> SearchJob | None:
        self.prune()
        return self._jobs.get(job_id)

    def prune(self) -> None:
        now = self._clock()
        expired = [
            jid
            for jid, job in self._jobs.items()
            if job.status != "running"
            and job.finished_at is not None
            and (now - job.finished_at) >= self._ttl_secs
        ]
        for jid in expired:
            self._jobs.pop(jid, None)

        if len(self._jobs) <= self._max_jobs:
            return

        # Evict oldest finished jobs first; never evict a running job.
        finished = sorted(
            (job for job in self._jobs.values() if job.status != "running"),
            key=lambda j: j.finished_at if j.finished_at is not None else j.created_at,
        )
        excess = len(self._jobs) - self._max_jobs
        for job in finished[:excess]:
            self._jobs.pop(job.job_id, None)

    async def start_and_wait(
        self,
        coro_factory: Callable[[ProgressCallback], Coroutine[Any, Any, dict[str, Any]]],
        *,
        operation: JobOperation,
        wait_secs: float,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Start an upstream request, waiting up to ``wait_secs`` before handing off."""
        if not math.isfinite(wait_secs) or wait_secs < 0:
            raise ValueError("wait_secs must be a finite number >= 0.")
        if self._closing:
            raise UpstreamAPIError("Server is shutting down; cannot start a new search job.")

        self.prune()
        if self.active_count >= self._max_running_jobs:
            raise UpstreamAPIError(
                f"Too many concurrent background search jobs ({self.active_count}); "
                "wait for existing jobs to complete before starting another."
            )
        job_id = f"xs_{secrets.token_hex(12)}"
        job = SearchJob(
            job_id=job_id,
            operation=operation,
            created_at=self._clock(),
        )

        def _update(update: ProgressUpdate) -> None:
            job.progress = update.message
            if update.searches_started is not None:
                job.searches_started = update.searches_started
            if on_progress is not None:
                on_progress(update)

        async def _runner() -> None:
            try:
                res = await coro_factory(_update)
            except asyncio.CancelledError:
                job.error = UpstreamAPIError("Search job was cancelled before completion.")
                job.status = "failed"
                job.finished_at = self._clock()
                job.done_event.set()
                if job.handed_off:
                    elapsed = max(0.0, job.finished_at - job.created_at)
                    logger.warning(
                        "Handed-off job %s (%s) cancelled after %.1fs.",
                        job.job_id,
                        job.operation,
                        elapsed,
                    )
                raise
            except Exception as exc:
                job.error = exc
                job.status = "failed"
                job.finished_at = self._clock()
                job.done_event.set()
                if job.handed_off:
                    elapsed = max(0.0, job.finished_at - job.created_at)
                    logger.warning(
                        "Handed-off job %s (%s) failed after %.1fs (%s: %s).",
                        job.job_id,
                        job.operation,
                        elapsed,
                        type(exc).__name__,
                        exc,
                    )
            else:
                job.result = res
                job.status = "completed"
                job.finished_at = self._clock()
                job.done_event.set()
                if job.handed_off:
                    elapsed = max(0.0, job.finished_at - job.created_at)
                    logger.info(
                        "Handed-off job %s (%s) completed after %.1fs.",
                        job.job_id,
                        job.operation,
                        elapsed,
                    )

        job.task = asyncio.create_task(_runner())
        self._jobs[job_id] = job

        if wait_secs == 0:
            job.handed_off = True
            return job.running_payload(self._clock())

        try:
            await asyncio.wait_for(job.done_event.wait(), timeout=wait_secs)
        except TimeoutError:
            if self._closing or job_id not in self._jobs:
                raise UpstreamAPIError("Search job was cancelled during server shutdown.") from None
            job.handed_off = True
            return job.running_payload(self._clock())
        except asyncio.CancelledError:
            # Caller disconnected before receiving job_id; cancel to avoid orphaned work.
            self._jobs.pop(job_id, None)
            if job.task is not None and not job.task.done():
                job.task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await job.task
            raise

        # Completed inside the synchronous window: return directly and discard job entry.
        self._jobs.pop(job_id, None)
        if job.error is not None:
            raise job.error.with_traceback(None)
        assert job.result is not None
        return job.result

    async def wait_for_result(
        self,
        job_id: str,
        *,
        wait_secs: float,
    ) -> dict[str, Any]:
        """Wait up to ``wait_secs`` for an existing job to finish and return its result."""
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValidationError("job_id must be a non-empty string.")
        if not math.isfinite(wait_secs) or wait_secs < 0:
            raise ValidationError("wait_secs must be a finite number >= 0.")

        cleaned_id = job_id.strip()
        self.prune()
        job = self._jobs.get(cleaned_id)
        if job is None:
            raise ValidationError(
                f"Unknown or expired job_id {cleaned_id!r}. Start a new x_search or "
                "x_read_thread call."
            )

        if job.status == "running" and wait_secs > 0:
            with suppress(TimeoutError):
                await asyncio.wait_for(job.done_event.wait(), timeout=wait_secs)

        if job.status == "running":
            return job.running_payload(self._clock())
        if job.error is not None:
            raise job.error.with_traceback(None)
        assert job.result is not None
        return job.result

    async def aclose(self) -> None:
        """Cancel and drain any running background tasks during server shutdown."""
        self._closing = True
        jobs = list(self._jobs.values())
        tasks = [job.task for job in jobs if job.task is not None and not job.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Finalize any job cancelled before _runner even started so waiters unblock cleanly.
        now = self._clock()
        for job in jobs:
            if not job.done_event.is_set():
                job.error = UpstreamAPIError("Search job was cancelled before completion.")
                job.status = "failed"
                job.finished_at = now
                job.done_event.set()
        self._jobs.clear()
