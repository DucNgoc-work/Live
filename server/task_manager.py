import asyncio
import uuid

class TaskManager:
    def __init__(self):
        self._tasks = {}

    def submit(self, name: str, coro) -> str:
        task_id = uuid.uuid4().hex[:8]
        self._tasks[task_id] = {"id": task_id, "name": name, "status": "running", "error": None}

        async def _runner():
            try:
                await coro
                self._tasks[task_id]["status"] = "done"
            except Exception as exc:
                self._tasks[task_id]["status"] = "failed"
                self._tasks[task_id]["error"] = str(exc)

        asyncio.create_task(_runner())
        return task_id

    def list_tasks(self) -> list:
        return list(self._tasks.values())

task_manager = TaskManager()
