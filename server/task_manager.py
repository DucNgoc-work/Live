import uuid
import asyncio
from server.admin_db import log_task, list_tasks

class TaskManager:
    def __init__(self):
        self._running = {}

    def create_task(self, task_type: str, coro):
        task_id = uuid.uuid4().hex[:8]
        log_task(task_id, task_type, "running", "Đang xử lý...")

        async def _runner():
            try:
                await coro
                log_task(task_id, task_type, "completed", "Hoàn tất")
            except Exception as e:
                log_task(task_id, task_type, "failed", str(e))
            finally:
                self._running.pop(task_id, None)

        self._running[task_id] = asyncio.create_task(_runner())
        return task_id

    def get_all(self):
        return list_tasks()

task_manager = TaskManager()
