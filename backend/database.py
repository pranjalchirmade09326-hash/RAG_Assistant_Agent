import sqlite3
from pathlib import Path
from typing import List, Dict
import uuid

DB_PATH = Path(__file__).parent / "app_data.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'Medium',
                category TEXT NOT NULL DEFAULT 'General',
                status TEXT NOT NULL DEFAULT 'Draft',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def ensure_session(session_id: str, first_message: str = "New Chat"):
    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not existing:
            title = (first_message[:36] + "...") if len(first_message) > 36 else first_message
            conn.execute("INSERT INTO sessions (id, title) VALUES (?, ?)", (session_id, title))
            conn.commit()


def save_message(session_id: str, role: str, content: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )
        conn.commit()


def get_session_messages(session_id: str) -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT role, content, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def list_sessions() -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at FROM sessions ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def create_ticket(
    title: str,
    description: str,
    priority: str = "Medium",
    category: str = "General",
    session_id: str = None,
) -> Dict:
    ticket_id = f"TKT-{str(uuid.uuid4())[:6].upper()}"
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO tickets (id, session_id, title, description, priority, category, status)
               VALUES (?, ?, ?, ?, ?, ?, 'Draft')""",
            (ticket_id, session_id, title, description, priority, category),
        )
        conn.commit()
    return {
        "id": ticket_id,
        "title": title,
        "description": description,
        "priority": priority,
        "category": category,
        "status": "Draft",
    }


def list_tickets() -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, session_id, title, description, priority, category, status, created_at FROM tickets ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]
