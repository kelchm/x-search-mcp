"""Unit tests for SearchJobStore hybrid sync-wait + async handoff lifecycle."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from x_search_mcp.errors import (
    AuthExpiredError,
    RateLimitError,
    UpstreamAPIError,
    ValidationError,
)
from x_search_mcp.jobs import ProgressCallback, ProgressUpdate, SearchJobStore


class TestSearchJobStore:
    async def test_fast_completion_returns_directly_and_discards_job(self) -> None:
        store = SearchJobStore()

        async def fast_op(on_progress: ProgressCallback) -> dict[str, Any]:
            on_progress(ProgressUpdate(message="Running x_search...", searches_started=1))
            await asyncio.sleep(0.01)
            return {"answer": "fast", "citations": []}

        res = await store.start_and_wait(fast_op, operation="x_search", wait_secs=1.0)
        assert res == {"answer": "fast", "citations": []}
        assert store.active_count == 0
        assert store._jobs == {}

    async def test_slow_op_hands_off_job_id_then_wait_for_result_is_idempotent(self) -> None:
        release = asyncio.Event()
        store = SearchJobStore()

        async def slow_op(on_progress: ProgressCallback) -> dict[str, Any]:
            on_progress(
                ProgressUpdate(
                    message="Running x_semantic_search (2 searches)...",
                    searches_started=2,
                )
            )
            await release.wait()
            return {"answer": "complete", "citations": ["https://x.com/alice/status/1"]}

        handoff = await store.start_and_wait(slow_op, operation="x_search", wait_secs=0.05)
        assert handoff["status"] == "running"
        assert handoff["job_id"].startswith("xs_")
        assert handoff["operation"] == "x_search"
        assert handoff["searches_started"] == 2
        assert "x_semantic_search" in handoff["progress"]
        assert "x_search_result" in handoff["next"]
        assert store.active_count == 1

        # Non-blocking poll while still running returns running snapshot
        still = await store.wait_for_result(handoff["job_id"], wait_secs=0.0)
        assert still["status"] == "running"
        assert still["job_id"] == handoff["job_id"]

        # Complete in background and retrieve result
        release.set()
        final = await store.wait_for_result(handoff["job_id"], wait_secs=1.0)
        assert final == {"answer": "complete", "citations": ["https://x.com/alice/status/1"]}
        assert store.active_count == 0

        # Duplicate poll remains idempotent until TTL expiry
        again = await store.wait_for_result(handoff["job_id"], wait_secs=1.0)
        assert again == final

    async def test_caller_cancel_before_handoff_cancels_task_but_poll_cancel_does_not(
        self,
    ) -> None:
        store = SearchJobStore()
        cancelled_first = False
        started_first = asyncio.Event()

        async def first_op(_on_progress: ProgressCallback) -> dict[str, Any]:
            nonlocal cancelled_first
            started_first.set()
            try:
                await asyncio.sleep(5.0)
                return {"answer": "never"}
            except asyncio.CancelledError:
                cancelled_first = True
                raise

        t_initial = asyncio.create_task(
            store.start_and_wait(first_op, operation="x_search", wait_secs=2.0)
        )
        await started_first.wait()
        t_initial.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_initial
        assert cancelled_first is True
        assert store.active_count == 0

        # Now test cancelling during wait_for_result AFTER handoff -> job stays alive!
        release_second = asyncio.Event()
        cancelled_second = False

        async def second_op(_on_progress: ProgressCallback) -> dict[str, Any]:
            nonlocal cancelled_second
            try:
                await release_second.wait()
                return {"answer": "survived poll cancel"}
            except asyncio.CancelledError:
                cancelled_second = True
                raise

        handoff = await store.start_and_wait(second_op, operation="x_search", wait_secs=0.03)
        job_id = handoff["job_id"]

        t_poll = asyncio.create_task(store.wait_for_result(job_id, wait_secs=2.0))
        await asyncio.sleep(0.02)
        t_poll.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_poll

        assert cancelled_second is False
        assert store.active_count == 1

        release_second.set()
        res = await store.wait_for_result(job_id, wait_secs=1.0)
        assert res == {"answer": "survived poll cancel"}

    async def test_preserves_xsearch_error_subclasses_across_handoff(self) -> None:
        store = SearchJobStore()
        release = asyncio.Event()

        async def failing_op(_on_progress: ProgressCallback) -> dict[str, Any]:
            await release.wait()
            raise AuthExpiredError("token revoked")

        handoff = await store.start_and_wait(failing_op, operation="x_search", wait_secs=0.03)
        release.set()
        with pytest.raises(AuthExpiredError, match=r"^AUTH_EXPIRED:.*token revoked"):
            await store.wait_for_result(handoff["job_id"], wait_secs=1.0)

        # Fast-path error also propagates directly
        async def fast_429(_on_progress: ProgressCallback) -> dict[str, Any]:
            raise RateLimitError("rate limited", retry_after="15")

        with pytest.raises(RateLimitError) as exc_info:
            await store.start_and_wait(fast_429, operation="x_search", wait_secs=1.0)
        assert exc_info.value.retry_after == "15"

    async def test_ttl_expiry_unknown_id_max_jobs_and_aclose(self) -> None:
        now = 100.0
        store = SearchJobStore(ttl_secs=10.0, max_jobs=2, monotonic_clock=lambda: now)

        with pytest.raises(ValidationError, match="Unknown or expired"):
            await store.wait_for_result("xs_missing", wait_secs=0.0)
        with pytest.raises(ValidationError, match="non-empty"):
            await store.wait_for_result("   ", wait_secs=0.0)

        release1 = asyncio.Event()
        release2 = asyncio.Event()
        release_run = asyncio.Event()

        async def op1(_cb: ProgressCallback) -> dict[str, Any]:
            await release1.wait()
            return {"n": 1}

        async def op2(_cb: ProgressCallback) -> dict[str, Any]:
            await release2.wait()
            return {"n": 2}

        async def op_running(_cb: ProgressCallback) -> dict[str, Any]:
            await release_run.wait()
            return {"n": 3}

        h1 = await store.start_and_wait(op1, operation="x_search", wait_secs=0.02)
        release1.set()
        assert await store.wait_for_result(h1["job_id"], wait_secs=1.0) == {"n": 1}

        now += 2.0
        h2 = await store.start_and_wait(op2, operation="x_search", wait_secs=0.02)
        release2.set()
        assert await store.wait_for_result(h2["job_id"], wait_secs=1.0) == {"n": 2}

        # Adding a 3rd running job evicts oldest finished job (h1), keeping running + h2
        now += 1.0
        h3 = await store.start_and_wait(op_running, operation="x_search", wait_secs=0.02)
        assert store.get(h1["job_id"]) is None
        assert store.get(h2["job_id"]) is not None
        assert store.get(h3["job_id"]) is not None

        # Advance past TTL -> h2 expires, running h3 stays
        now += 15.0
        with pytest.raises(ValidationError, match="Unknown or expired"):
            await store.wait_for_result(h2["job_id"], wait_secs=0.0)
        assert store.get(h3["job_id"]) is not None

        # aclose cancels and drains running tasks
        await store.aclose()
        assert store.active_count == 0
        assert store._jobs == {}

    async def test_aclose_unblocks_concurrent_poller_with_clean_error_and_active_cap(
        self,
    ) -> None:
        store = SearchJobStore(max_jobs=1)
        never = asyncio.Event()

        async def slow(_cb: ProgressCallback) -> dict[str, Any]:
            await never.wait()
            return {"ok": True}

        handoff = await store.start_and_wait(slow, operation="x_search", wait_secs=0.02)
        job_id = handoff["job_id"]

        # Active cap rejects a second concurrent running job cleanly
        with pytest.raises(UpstreamAPIError, match="Too many concurrent background search jobs"):
            await store.start_and_wait(slow, operation="x_search", wait_secs=0.02)

        # Concurrent poll receives clean UpstreamAPIError (never AssertionError) on aclose
        poller = asyncio.create_task(store.wait_for_result(job_id, wait_secs=5.0))
        await asyncio.sleep(0.02)
        await store.aclose()
        with pytest.raises(UpstreamAPIError, match="cancelled"):
            await poller

    async def test_aclose_before_runner_starts_unblocks_waiter_and_rejects_admissions(
        self,
    ) -> None:
        store = SearchJobStore()
        never = asyncio.Event()

        async def slow(_cb: ProgressCallback) -> dict[str, Any]:
            await never.wait()
            return {"ok": True}

        # Schedule start_and_wait, then immediately close before _runner even gets a turn
        waiter = asyncio.create_task(
            store.start_and_wait(slow, operation="x_search", wait_secs=0.05)
        )
        # Let start_and_wait create the job & enter wait_for, then close immediately
        await asyncio.sleep(0)
        await store.aclose()
        with pytest.raises(UpstreamAPIError, match="cancelled"):
            await waiter

        # New admissions after aclose() are rejected immediately
        with pytest.raises(UpstreamAPIError, match="shutting down"):
            await store.start_and_wait(slow, operation="x_search", wait_secs=0.05)

    async def test_max_running_jobs_enforced_independently_of_max_jobs(self) -> None:
        store = SearchJobStore(max_jobs=10, max_running_jobs=2)
        rel1 = asyncio.Event()
        rel2 = asyncio.Event()

        async def op1(_cb: ProgressCallback) -> dict[str, Any]:
            await rel1.wait()
            return {"n": 1}

        async def op2(_cb: ProgressCallback) -> dict[str, Any]:
            await rel2.wait()
            return {"n": 2}

        h1 = await store.start_and_wait(op1, operation="x_search", wait_secs=0.02)
        h2 = await store.start_and_wait(op2, operation="x_search", wait_secs=0.02)
        assert store.active_count == 2

        with pytest.raises(UpstreamAPIError, match="Too many concurrent background search jobs"):
            await store.start_and_wait(op1, operation="x_search", wait_secs=0.02)

        rel1.set()
        assert await store.wait_for_result(h1["job_id"], wait_secs=1.0) == {"n": 1}
        assert store.active_count == 1
        # Both completed h1 and running h2 remain stored under max_jobs=10
        assert store.get(h1["job_id"]) is not None
        assert store.get(h2["job_id"]) is not None

        rel2.set()
        assert await store.wait_for_result(h2["job_id"], wait_secs=1.0) == {"n": 2}
