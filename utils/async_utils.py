import asyncio
from functools import partial
from typing import Any, Callable, Coroutine, Optional, TypeVar

T = TypeVar("T")


async def run_in_thread(func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(func, *args, **kwargs))


def safe_create_task(
    coro: Coroutine[Any, Any, T],
    name: Optional[str] = None,
    on_error: Optional[Callable[[BaseException], None]] = None,
) -> asyncio.Task[T]:
    task = asyncio.create_task(coro, name=name)

    def _done_cb(t: asyncio.Task[T]) -> None:
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None and on_error is not None:
            on_error(exc)

    task.add_done_callback(_done_cb)
    return task


async def cancel_task(task: Optional[asyncio.Task[Any]], timeout: float = 2.0) -> None:
    if task is None or task.done():
        return
    task.cancel()
    try:
        await asyncio.wait_for(task, timeout=timeout)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass
