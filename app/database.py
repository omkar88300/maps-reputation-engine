import os
import sqlite3
from datetime import datetime
import pandas as pd

DB_PATH = os.path.join("data", "reputation.db")


def init_db() -> None:
    os.makedirs("data", exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                business_name TEXT NOT NULL,
                reviewer_name TEXT NOT NULL,
                rating INTEGER NOT NULL,
                review_text TEXT NOT NULL,
                aspects TEXT,
                urgency TEXT,
                public_reply TEXT,
                owner_alert TEXT
            )
            """
        )
        conn.commit()


def save_review(
    business_name: str,
    reviewer_name: str,
    rating: int,
    review_text: str,
    aspects: list[str],
    urgency: str,
    public_reply: str,
    owner_alert: str,
) -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO reviews (
                created_at, business_name, reviewer_name, rating,
                review_text, aspects, urgency, public_reply, owner_alert
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                business_name,
                reviewer_name,
                int(rating),
                review_text,
                ", ".join(aspects),
                urgency,
                public_reply,
                owner_alert,
            ),
        )
        conn.commit()


def load_all_reviews() -> pd.DataFrame:
    init_db()
    sample_path = os.path.join("data", "sample_reviews.csv")
    base_df = (
        pd.read_csv(sample_path)
        if os.path.exists(sample_path)
        else pd.DataFrame(columns=["reviewer_name", "rating", "review_text"])
    )
    with sqlite3.connect(DB_PATH) as conn:
        db_df = pd.read_sql_query(
            "SELECT reviewer_name, rating, review_text FROM reviews ORDER BY id ASC",
            conn,
        )
    if db_df.empty:
        return base_df
    return pd.concat([base_df, db_df], ignore_index=True)

def clear_custom_reviews() -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM reviews")
        conn.commit()

def clear_custom_reviews() -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute('DELETE FROM reviews')
        conn.commit()

