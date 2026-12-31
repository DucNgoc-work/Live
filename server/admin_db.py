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

def delete_avatar(avatar_id: str):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM avatars WHERE avatar_id = ?", (avatar_id,))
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


class AdminDB:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        init_db()

    def init_db(self):
        init_db()

    def upsert_avatar(self, avatar_id: str, name: str, model: str = "wav2lip", img_size: int = 256, description: str = ""):
        upsert_avatar(avatar_id, name, model, img_size, description)

    def list_avatars(self):
        return list_avatars()

    def log_task(self, task_id: str, task_type: str, status: str, message: str = ""):
        log_task(task_id, task_type, status, message)

    def list_tasks(self):
        return list_tasks()

    def add_log(self, session_id, mode: str, text: str, reply: str = ""):
        init_db()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    mode TEXT,
                    text TEXT,
                    reply TEXT,
                    created_at REAL
                )
                """
            )
            conn.execute(
                "INSERT INTO chat_logs (session_id, mode, text, reply, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(session_id), mode, text, reply, time.time()),
            )
            conn.commit()


admin_db = AdminDB()
