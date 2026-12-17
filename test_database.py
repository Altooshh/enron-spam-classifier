import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.database import create_database, get_email_summary


def test_database_creation_and_sql_queries(tmp_path):
    csv_path = tmp_path / "emails.csv"
    db_path = tmp_path / "emails.db"
    pd.DataFrame([
        ["m1", "Free", "Win money", "spam", "2024-01-01"],
        ["m2", "Meeting", "See you", "ham", "2024-01-02"],
        ["m3", "Offer", "Claim prize", "spam", "2024-01-03"],
    ]).to_csv(csv_path, index=False, header=True)

    create_database(csv_path, db_path)
    summary = get_email_summary(db_path)
    assert dict(zip(summary["label"], summary["total_emails"])) == {"ham": 1, "spam": 2}

    with sqlite3.connect(db_path) as connection:
        joined = connection.execute("""
            SELECT COUNT(*) FROM emails
            JOIN labels ON emails.label_id = labels.label_id
            WHERE labels.label = 'spam'
        """).fetchone()[0]
    assert joined == 2


def test_missing_csv_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_database(tmp_path / "missing.csv", tmp_path / "emails.db")


def test_empty_csv_raises_value_error(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("")
    with pytest.raises(ValueError):
        create_database(csv_path, tmp_path / "emails.db")
