import asyncio
from typing import Awaitable, Callable

async def run_in_executor(func: Callable, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, func, *args)
