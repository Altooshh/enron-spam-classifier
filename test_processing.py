import pandas as pd
import pytest

from src.processing import EmailProcessor


def sample_data():
    return pd.DataFrame({
        "subject": [" Free offer ", None, "Meeting"],
        "message": ["Win now", "Hello", "Tomorrow"],
        "label": ["SPAM", "ham", "ham"],
        "date": ["2024-01-01", "2024-01-02", "not-a-date"]
    })


def test_clean_data_normalizes_labels_and_missing_text():
    processor = EmailProcessor(sample_data())
    cleaned = processor.clean_data()
    assert cleaned.loc[0, "label"] == "spam"
    assert cleaned.loc[1, "subject"] == ""
    assert processor.quality_report["invalid_dates"] == 1


def test_exact_duplicates_are_removed():
    data = pd.concat([sample_data(), sample_data().iloc[[0]]], ignore_index=True)
    processor = EmailProcessor(data)
    cleaned = processor.clean_data()
    assert len(cleaned) == 3
    assert processor.quality_report["duplicate_rows_removed"] == 1


def test_invalid_label_raises_value_error():
    data = sample_data()
    data.loc[0, "label"] = "unknown"
    with pytest.raises(ValueError, match="Invalid labels"):
        EmailProcessor(data).clean_data()


def test_empty_dataframe_raises_value_error():
    data = pd.DataFrame(columns=["subject", "message", "label"])
    with pytest.raises(ValueError, match="empty"):
        EmailProcessor(data).clean_data()


def test_missing_column_raises_value_error():
    data = pd.DataFrame({"subject": ["Hi"], "label": ["ham"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        EmailProcessor(data).clean_data()


def test_feature_engineering_creates_expected_columns():
    processor = EmailProcessor(sample_data())
    processor.clean_data()
    result = processor.create_features()
    assert result.loc[0, "combined_text"] == "Free offer Win now"
    assert result.loc[0, "message_length"] == 7
    assert result.loc[0, "subject_length"] == 10
