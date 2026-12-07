"""The shared shield that finishes a settlement however the request ends.

The work here stands in for a usage write or a charge: it holds until the test releases it, so a cancellation
lands while it is still running, and reports whether it reached its end.
"""

import asyncio
from collections.abc import Awaitable, Coroutine
from typing import Any

import anyio
import pytest

from gateway.services.tools._run_to_completion import run_to_completion


async def _held_work(hold: asyncio.Event, release: asyncio.Event, settled: list[str]) -> str:
    hold.set()
    await release.wait()
    settled.append("done")
    return "the result"


def _request(work: Awaitable[str], failures: list[BaseException]) -> Coroutine[Any, Any, None]:
    """Await ``work`` through the shield, recording what the caller is left with."""

    async def request() -> None:
        try:
            await run_to_completion(work)
        except BaseException as exc:
            failures.append(exc)
            raise

    return request()


@pytest.mark.asyncio
async def test_it_returns_what_the_work_returned_when_nothing_cancels_it() -> None:
    assert await run_to_completion(asyncio.sleep(0, result="the result")) == "the result"


@pytest.mark.asyncio
async def test_a_canceled_request_still_finishes_the_work_and_raises_its_cancellation() -> None:
    """A plain ``task.cancel()`` goes through an anyio shield, so the work is on a task of its own."""
    settled: list[str] = []
    failures: list[BaseException] = []
    hold, release = asyncio.Event(), asyncio.Event()

    task = asyncio.create_task(_request(_held_work(hold, release, settled), failures))
    with anyio.fail_after(5):
        await hold.wait()
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert settled == ["done"]
    assert [type(exc) for exc in failures] == [asyncio.CancelledError]


@pytest.mark.asyncio
async def test_repeated_cancellations_finish_the_work_once_and_leave_one_cancellation() -> None:
    """Every cancellation after the first is swallowed too, so a server that hangs up twice bills once."""
    settled: list[str] = []
    hold, release = asyncio.Event(), asyncio.Event()
    running = 0

    async def work() -> str:
        nonlocal running
        running += 1
        return await _held_work(hold, release, settled)

    async def request() -> None:
        try:
            await run_to_completion(work())
        except asyncio.CancelledError:
            raise

    task = asyncio.create_task(request())
    with anyio.fail_after(5):
        await hold.wait()
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0.01)  # lets the cancellation land before the next one is asked for
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert (running, settled) == (1, ["done"])


@pytest.mark.asyncio
async def test_a_timeout_does_not_swallow_a_cancellation_the_caller_also_made() -> None:
    """A hang-up during the settlement is reported as one, not as the timeout that had also expired.

    ``asyncio.timeout`` fires while the work is shielded and an outside ``task.cancel()`` lands on the call
    during it. The work still finishes, and the caller sees the cancellation, so nothing answers a request
    whose client has already gone. Uncancelling here would eat the outside cancel and leave the task running.
    """
    settled: list[str] = []
    hold, release = asyncio.Event(), asyncio.Event()
    running = 0

    async def work() -> str:
        nonlocal running
        running += 1
        return await _held_work(hold, release, settled)

    async def request() -> None:
        async with asyncio.timeout(0.01):
            await run_to_completion(work())

    task = asyncio.create_task(request())
    with anyio.fail_after(5):
        await hold.wait()
        await asyncio.sleep(0.05)  # the timeout fires while the work is still shielded
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task

    assert not isinstance(caught.value, TimeoutError)
    assert (running, settled) == (1, ["done"])


@pytest.mark.asyncio
async def test_a_cancel_scope_that_asked_for_the_cancellation_still_absorbs_it() -> None:
    """The work finishes, and the scope that cancelled the request catches the cancellation it made."""
    settled: list[str] = []
    hold, release = asyncio.Event(), asyncio.Event()
    scopes: list[anyio.CancelScope] = []

    async def request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await run_to_completion(_held_work(hold, release, settled))

    task = asyncio.create_task(request())
    with anyio.fail_after(5):
        await hold.wait()
        scopes[0].cancel()
        release.set()
        await task

    assert settled == ["done"]
    assert scopes[0].cancelled_caught is True


@pytest.mark.asyncio
async def test_the_works_own_failure_is_raised_before_the_cancellation() -> None:
    """A write that fails after its client left reports the write, not the hang-up."""
    hold, release = asyncio.Event(), asyncio.Event()

    async def work() -> str:
        hold.set()
        await release.wait()
        raise RuntimeError("the writer is gone")

    task = asyncio.create_task(run_to_completion(work()))
    with anyio.fail_after(5):
        await hold.wait()
        task.cancel()
        release.set()
        with pytest.raises(RuntimeError, match="the writer is gone"):
            await task
