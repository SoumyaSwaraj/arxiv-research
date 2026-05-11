"""Tiny async helpers: bounded gather, sync-wrapper for notebook callers."""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, Iterable, TypeVar

T = TypeVar("T")


async def gather_bounded(coros: Iterable[Awaitable[T]], limit: int = 6) -> list[T]:
    sem = asyncio.Semaphore(limit)

    async def _run(c: Awaitable[T]) -> T:
        async with sem:
            return await c

    return await asyncio.gather(*[_run(c) for c in coros])


def run_sync(coro: Awaitable[T]) -> T:
    """Run an async coroutine, working from both notebooks and scripts."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # type: ignore[arg-type]

    # In an active loop (notebook): use a thread to avoid nested-loop errors.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()  # type: ignore[arg-type]
