import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join("data", "admin.db")

class AdminDB:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    mode TEXT,
                    user_text TEXT,
                    reply_text TEXT,
                    created_at TEXT
                )
                """
            )

    def add_log(self, session_id: str, mode: str, user_text: str, reply_text: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO chat_logs (session_id, mode, user_text, reply_text, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, mode, user_text, reply_text, datetime.now().isoformat(timespec="seconds")),
            )

    def recent_logs(self, limit: int = 30) -> list:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, session_id, mode, user_text, reply_text, created_at FROM chat_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "session_id": r[1],
                "mode": r[2],
                "user_text": r[3],
                "reply_text": r[4],
                "created_at": r[5],
            }
            for r in rows
        ]

admin_db = AdminDB()
