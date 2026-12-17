"""Data cleaning and feature engineering for email records."""

import pandas as pd


class EmailProcessor:
    """Clean email records and create features used by the spam classifier."""

    REQUIRED_COLUMNS = {"subject", "message", "label"}

    def __init__(self, data: pd.DataFrame):
        """Store a defensive copy of the input data."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        self.data = data.copy()
        self.quality_report = {}

    def clean_data(self) -> pd.DataFrame:
        """Validate columns, normalize labels, handle missing text and duplicates."""
        missing_columns = self.REQUIRED_COLUMNS - set(self.data.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
        if self.data.empty:
            raise ValueError("Dataset is empty")

        before = len(self.data)
        self.data["subject"] = self.data["subject"].fillna("").astype(str).str.strip()
        self.data["message"] = self.data["message"].fillna("").astype(str)
        self.data["label"] = self.data["label"].astype(str).str.strip().str.lower()

        invalid_labels = sorted(set(self.data["label"]) - {"spam", "ham"})
        if invalid_labels:
            raise ValueError(f"Invalid labels found: {invalid_labels}")

        # Remove exact duplicate records; keep the first occurrence.
        self.data = self.data.drop_duplicates().reset_index(drop=True)

        # Convert date values when a date column exists. Invalid dates are retained
        # as missing values and counted rather than silently discarded.
        invalid_dates = 0
        if "date" in self.data.columns:
            parsed_dates = pd.to_datetime(self.data["date"], errors="coerce")
            invalid_dates = int(parsed_dates.isna().sum())
            self.data["date"] = parsed_dates

        self.quality_report = {
            "rows_before_cleaning": before,
            "duplicate_rows_removed": before - len(self.data),
            "invalid_dates": invalid_dates,
            "missing_subjects_filled": int((self.data["subject"] == "").sum()),
            "empty_messages": int((self.data["message"].str.strip() == "").sum()),
        }
        assert not self.data.empty, "No records remain after cleaning"
        assert self.data["label"].isin(["spam", "ham"]).all()
        return self.data

    def create_features(self) -> pd.DataFrame:
        """Create combined text and numeric length features."""
        if self.data.empty:
            raise ValueError("Call clean_data() before creating features")
        self.data["combined_text"] = (
            self.data["subject"].fillna("").astype(str) + " " +
            self.data["message"].fillna("").astype(str)
        ).str.strip()
        self.data["message_length"] = (
            self.data["message"].fillna("").astype(str).str.len()
        )
        self.data["subject_length"] = (
            self.data["subject"].fillna("").astype(str).str.len()
        )
        assert (self.data["message_length"] >= 0).all()
        assert (self.data["subject_length"] >= 0).all()

        # Flag unusually long messages using the IQR rule; do not delete them.
        q1 = self.data["message_length"].quantile(0.25)
        q3 = self.data["message_length"].quantile(0.75)
        upper_bound = q3 + 1.5 * (q3 - q1)
        self.quality_report["long_message_outliers_flagged"] = int(
            (self.data["message_length"] > upper_bound).sum()
        )
        return self.data
