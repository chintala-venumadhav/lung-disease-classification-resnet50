"""
database.py
-----------
SQLite persistence layer for chest X-ray prediction history and statistics.
"""

from datetime import datetime, timezone
import json
import os
import sqlite3


def _connect(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path):
    """Create the predictions table if it does not already exist."""
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT,
                gradcam_filename TEXT,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                quality_status TEXT NOT NULL,
                quality_score INTEGER NOT NULL,
                quality_warnings_json TEXT NOT NULL,
                model_name TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _row_to_dict(row):
    if row is None:
        return None
    item = dict(row)
    item["probabilities"] = json.loads(item.pop("probabilities_json", "{}"))
    item["quality_warnings"] = json.loads(item.pop("quality_warnings_json", "[]"))
    return item


def insert_prediction(
    db_path,
    original_filename,
    stored_filename,
    gradcam_filename,
    predicted_class,
    confidence,
    probabilities,
    quality_status,
    quality_score,
    quality_warnings,
    model_name,
):
    """Insert a new prediction record and return its integer ID."""
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                created_at, original_filename, stored_filename, gradcam_filename,
                predicted_class, confidence, probabilities_json,
                quality_status, quality_score, quality_warnings_json, model_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                original_filename,
                stored_filename,
                gradcam_filename,
                predicted_class,
                round(float(confidence), 2),
                json.dumps(probabilities),
                quality_status,
                int(quality_score),
                json.dumps(quality_warnings or []),
                model_name,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_prediction(db_path, pred_id):
    """Fetch a single prediction record by ID."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?",
            (pred_id,),
        ).fetchone()
    return _row_to_dict(row)


def list_predictions(db_path, class_filter=None, search=None, limit=100):
    """List prediction records ordered newest first, with optional filters."""
    clauses = []
    params = []
    if class_filter and class_filter != "ALL":
        clauses.append("predicted_class = ?")
        params.append(class_filter)
    if search:
        clauses.append("LOWER(original_filename) LIKE ?")
        params.append(f"%{search.strip().lower()}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM predictions {where_sql} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def delete_prediction(db_path, pred_id):
    """Delete a prediction record by ID. Returns True if a row was deleted."""
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        conn.commit()
        return cur.rowcount > 0


def get_prediction_stats(db_path):
    """Aggregate real prediction statistics from SQLite for the admin dashboard."""
    with _connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        avg_conf_row = conn.execute("SELECT AVG(confidence) FROM predictions").fetchone()[0]
        warn_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE quality_status != 'good'"
        ).fetchone()[0]

        class_rows = conn.execute(
            """
            SELECT predicted_class, COUNT(*) AS count, AVG(confidence) AS avg_confidence
            FROM predictions
            GROUP BY predicted_class
            ORDER BY count DESC
            """
        ).fetchall()

        daily_rows = conn.execute(
            """
            SELECT SUBSTR(created_at, 1, 10) AS day, COUNT(*) AS count
            FROM predictions
            GROUP BY day
            ORDER BY day DESC
            LIMIT 14
            """
        ).fetchall()

    return {
        "total_predictions": int(total),
        "average_confidence": round(float(avg_conf_row or 0.0), 2),
        "quality_warning_count": int(warn_count),
        "quality_warning_rate": round((warn_count / total * 100.0), 2) if total else 0.0,
        "by_class": [
            {
                "predicted_class": r["predicted_class"],
                "count": int(r["count"]),
                "avg_confidence": round(float(r["avg_confidence"] or 0.0), 2),
            }
            for r in class_rows
        ],
        "daily_counts": [
            {"day": r["day"], "count": int(r["count"])}
            for r in reversed(daily_rows)
        ],
    }
