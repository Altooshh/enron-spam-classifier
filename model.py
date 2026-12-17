"""Feature preparation and machine-learning pipeline definitions."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from src.processing import EmailProcessor


def prepare_features(data: pd.DataFrame):
    """Return model features and binary targets from a validated email dataset."""
    processor = EmailProcessor(data)
    cleaned = processor.clean_data()
    cleaned = processor.create_features()

    X = cleaned[["combined_text", "message_length", "subject_length"]].copy()
    y = cleaned["label"].map({"ham": 0, "spam": 1})

    if y.isna().any():
        raise ValueError("Target contains labels that cannot be encoded")
    assert len(X) == len(y) and len(X) > 0
    return X, y.astype(int)


def create_preprocessor():
    """Create text and numeric preprocessing inside a ColumnTransformer."""
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=1000,
                    ngram_range=(1, 2),
                    stop_words="english"
                ),
                "combined_text"
            ),
            (
                "numbers",
                MinMaxScaler(),
                ["message_length", "subject_length"]
            )
        ]
    )


def create_models():
    """Return the two classification algorithms compared in this project."""
    return {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(max_iter=500, solver="liblinear")
    }


def create_pipeline(model):
    """Combine preprocessing and a classifier into one leakage-safe pipeline."""
    return Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", model)
    ])
