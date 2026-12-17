"""SQLite database creation and querying for the Enron email dataset."""

import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "enron_spam_data.csv"
DB_PATH = BASE_DIR / "data" / "emails.db"


def create_database(csv_path=CSV_PATH, db_path=DB_PATH):
    """Load the CSV into normalized labels/emails tables and return the DB path."""
    csv_path = Path(csv_path)
    db_path = Path(db_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    try:
        data = pd.read_csv(csv_path)
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(f"Could not read dataset: {exc}") from exc

    if data.empty:
        raise ValueError("Dataset is empty")
    if len(data.columns) != 5:
        raise ValueError("Dataset must contain exactly 5 columns.")

    data.columns = ["message_id", "subject", "message", "label", "date"]
    data["subject"] = data["subject"].fillna("").astype(str)
    data["message"] = data["message"].fillna("").astype(str)
    data["date"] = data["date"].fillna("").astype(str)
    data["message_id"] = data["message_id"].fillna("").astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.lower()

    if data["message_id"].eq("").any():
        raise ValueError("Dataset contains missing message_id values")
    if not data["label"].isin(["spam", "ham"]).all():
        raise ValueError("Dataset contains invalid email labels.")

    # Remove exact duplicate rows before insertion.
    data = data.drop_duplicates().reset_index(drop=True)
    label_ids = {"ham": 1, "spam": 2}
    data["label_id"] = data["label"].map(label_ids)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sqlite3.connect(db_path) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS labels (
                    label_id INTEGER PRIMARY KEY,
                    label TEXT UNIQUE NOT NULL
                );
                CREATE TABLE IF NOT EXISTS emails (
                    email_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL,
                    subject TEXT,
                    message TEXT,
                    date TEXT,
                    label_id INTEGER NOT NULL,
                    FOREIGN KEY (label_id) REFERENCES labels(label_id)
                );
            """)
            # Replace table contents in one transaction without dropping the schema.
            connection.execute("DELETE FROM emails")
            connection.execute("DELETE FROM labels")
            connection.executemany(
                "INSERT INTO labels (label_id, label) VALUES (?, ?)",
                [(value, key) for key, value in label_ids.items()]
            )
            rows = data[
                ["message_id", "subject", "message", "date", "label_id"]
            ].itertuples(index=False, name=None)
            connection.executemany("""
                INSERT INTO emails
                (message_id, subject, message, date, label_id)
                VALUES (?, ?, ?, ?, ?)
            """, rows)
            count = connection.execute(
                "SELECT COUNT(*) FROM emails"
            ).fetchone()[0]
            assert count == len(data), "Not all records were inserted"
    except sqlite3.Error as exc:
        raise RuntimeError(f"SQLite operation failed: {exc}") from exc

    print(f"Database created successfully: {count} emails")
    return db_path


def get_email_summary(db_path=DB_PATH):
    """Return email counts by label using JOIN and GROUP BY."""
    with sqlite3.connect(db_path) as connection:
        return pd.read_sql_query("""
            SELECT labels.label, COUNT(emails.email_id) AS total_emails
            FROM emails
            JOIN labels ON emails.label_id = labels.label_id
            GROUP BY labels.label
            ORDER BY labels.label
        """, connection)


def main():
    """Create the database and show example SQL queries."""
    create_database()
    print("\nEmail distribution:")
    print(get_email_summary().to_string(index=False))
    with sqlite3.connect(DB_PATH) as connection:
        examples = pd.read_sql_query("""
            SELECT emails.subject, labels.label
            FROM emails
            JOIN labels ON emails.label_id = labels.label_id
            WHERE labels.label = 'spam'
            LIMIT 5
        """, connection)
    print("\nExample spam emails:")
    print(examples)


if __name__ == "__main__":
    main()
