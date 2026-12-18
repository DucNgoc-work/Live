import asyncio
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app

async def _smoke_check():
    app = create_app()
    routes = [r.resource.canonical for r in app.router.routes() if r.resource]
    assert "/api/asr/health" in routes
    assert "/offer" in routes
    assert "/human" in routes
    print("Smoke test OK! Tong so routes:", len(routes))

if __name__ == "__main__":
    asyncio.run(_smoke_check())
