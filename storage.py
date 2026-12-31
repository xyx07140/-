import sqlite3
import csv
import io
import threading
from datetime import datetime
from ..config import RECORD_DB

_lock = threading.Lock()


def init_db():
    RECORD_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(RECORD_DB) as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS detect_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            model TEXT NOT NULL,
            source_type TEXT NOT NULL,
            helmet_count INTEGER NOT NULL,
            no_helmet_count INTEGER NOT NULL,
            violation_rate REAL NOT NULL,
            inference_ms REAL NOT NULL,
            image_path TEXT
        )
        """)


def insert_record(model, source_type, helmet_count, no_helmet_count,
                  violation_rate, inference_ms, image_path=""):
    with _lock:
        with sqlite3.connect(RECORD_DB) as con:
            con.execute("""
            INSERT INTO detect_records
            (created_at, model, source_type, helmet_count, no_helmet_count,
             violation_rate, inference_ms, image_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(timespec="seconds"),
                model, source_type, int(helmet_count), int(no_helmet_count),
                float(violation_rate), float(inference_ms), image_path
            ))


def query_records(limit=50, offset=0):
    with sqlite3.connect(RECORD_DB) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT * FROM detect_records ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset)
        ).fetchall()
    return [dict(r) for r in rows]


def export_csv():
    rows = query_records(limit=100000, offset=0)
    output = io.StringIO()
    if not rows:
        output.write("id,created_at,model,source_type,helmet_count,no_helmet_count,violation_rate,inference_ms,image_path\n")
        return output.getvalue()
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
