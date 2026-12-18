import os
import sqlite3
import time

DB_PATH = "data/admin.db"

def init_db():
    os.makedirs("data", exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS avatars (
                avatar_id TEXT PRIMARY KEY,
                name TEXT,
                model TEXT DEFAULT 'wav2lip',
                img_size INTEGER DEFAULT 256,
                description TEXT DEFAULT '',
                created_at REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                task_type TEXT,
                status TEXT,
                message TEXT,
                created_at REAL
            )
        """)
        conn.commit()

def upsert_avatar(avatar_id: str, name: str, model: str = "wav2lip", img_size: int = 256, description: str = ""):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO avatars (avatar_id, name, model, img_size, description, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(avatar_id) DO UPDATE SET
                name=excluded.name,
                model=excluded.model,
                img_size=excluded.img_size,
                description=excluded.description
        """, (avatar_id, name, model, img_size, description, time.time()))
        conn.commit()

def list_avatars():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM avatars ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

def log_task(task_id: str, task_type: str, status: str, message: str = ""):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO tasks (task_id, task_type, status, message, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                status=excluded.status,
                message=excluded.message
        """, (task_id, task_type, status, message, time.time()))
        conn.commit()

def list_tasks():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT 50").fetchall()
        return [dict(r) for r in rows]
