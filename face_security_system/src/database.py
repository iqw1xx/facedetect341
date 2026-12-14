"""
database.py
Слой доступа к данным (SQLite). Хранит:
  - persons: зарегистрированных людей (id, имя, категория, дата регистрации)
  - events:  журнал событий распознавания (кто, когда, с какой уверенностью,
             путь к скриншоту, к какой камере/зоне относится событие)

Использование SQLite достаточно для учебного проекта и не требует
установки отдельного сервера БД.
"""

import sqlite3
import datetime
from contextlib import contextmanager

import config


def _connect():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def get_cursor():
    conn = _connect()
    try:
        cur = conn.cursor()
        yield cur
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Создаёт таблицы, если они ещё не существуют."""
    with get_cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                enrolled_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER,
                person_name TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL,
                camera_zone TEXT,
                screenshot_path TEXT,
                timestamp TEXT NOT NULL
            )
        """)


# ---------- Персоны ----------

def add_person(name: str, category: str) -> int:
    with get_cursor() as cur:
        cur.execute(
            "INSERT INTO persons (name, category, enrolled_at) VALUES (?, ?, ?)",
            (name, category, datetime.datetime.now().isoformat(timespec="seconds")),
        )
        return cur.lastrowid


def get_all_persons():
    with get_cursor() as cur:
        cur.execute("SELECT * FROM persons ORDER BY id")
        return cur.fetchall()


def get_person(person_id: int):
    with get_cursor() as cur:
        cur.execute("SELECT * FROM persons WHERE id = ?", (person_id,))
        return cur.fetchone()


def update_person_category(person_id: int, category: str):
    with get_cursor() as cur:
        cur.execute("UPDATE persons SET category = ? WHERE id = ?", (category, person_id))


def delete_person(person_id: int):
    with get_cursor() as cur:
        cur.execute("DELETE FROM persons WHERE id = ?", (person_id,))


# ---------- События ----------

def log_event(person_id, person_name, category, confidence, camera_zone, screenshot_path):
    with get_cursor() as cur:
        cur.execute("""
            INSERT INTO events (person_id, person_name, category, confidence,
                                 camera_zone, screenshot_path, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            person_id, person_name, category, confidence, camera_zone,
            screenshot_path, datetime.datetime.now().isoformat(timespec="seconds"),
        ))


def get_recent_events(limit: int = 200):
    with get_cursor() as cur:
        cur.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        return cur.fetchall()
