import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.model import prepare_features, create_preprocessor, create_models, create_pipeline


def sample_data():
    return pd.DataFrame({
        "subject": ["Free money", "Win prize", "Team meeting", "Project update"],
        "message": ["Get free money now", "You won a prize", "Meeting tomorrow", "Project update attached"],
        "label": ["spam", "spam", "ham", "ham"]
    })


def test_prepare_features():
    X, y = prepare_features(sample_data())
    assert len(X) == 4
    assert list(y) == [1, 1, 0, 0]
    assert {"combined_text", "message_length", "subject_length"} == set(X.columns)


def test_preprocessor_and_models():
    assert create_preprocessor() is not None
    models = create_models()
    assert set(models) == {"Naive Bayes", "Logistic Regression"}


def test_create_pipeline_returns_sklearn_pipeline():
    pipeline = create_pipeline(create_models()["Naive Bayes"])
    assert isinstance(pipeline, Pipeline)


def test_model_can_train_and_predict():
    X, y = prepare_features(sample_data())
    for model in create_models().values():
        pipeline = create_pipeline(model)
        pipeline.fit(X, y)
        predictions = pipeline.predict(X)
        assert len(predictions) == len(y)
        assert set(predictions).issubset({0, 1})


def test_missing_required_column_is_rejected():
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_features(pd.DataFrame({"subject": ["Hi"], "label": ["ham"]}))
