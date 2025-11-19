import json

import pandas as pd
import pytest

import train


@pytest.fixture
def trimmed_training_data(small_processed_df: pd.DataFrame) -> pd.DataFrame:
    return (
        small_processed_df.sort_values(["unit_id", "time_in_cycles"])
        .groupby("unit_id")
        .head(25)
        .reset_index(drop=True)
    )


@pytest.mark.integration
def test_training_pipeline_generates_artifacts_and_prevents_leakage(
    tmp_path, trimmed_training_data, monkeypatch
):
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train_processed.csv"
    trimmed_training_data.to_csv(train_path, index=False)

    monkeypatch.setattr(train, "DATA_DIR", processed_dir)
    monkeypatch.setattr(train, "MODEL_DIR", model_dir)
    monkeypatch.setattr(train, "log_memory_usage", lambda: None)

    captured = {}
    original_create = train.create_rolling_features

    def capture_create_features(df, y, window=train.WINDOW_SIZE):
        features, target = original_create(df, y, window)
        captured["features"] = features
        captured["target"] = target
        return features, target

    monkeypatch.setattr(train, "create_rolling_features", capture_create_features)

    original_train_model = train.train_model

    def fast_train_model(X, y, params=None):
        params = params or {}
        params.update({"n_estimators": 10, "max_depth": 3, "tree_method": "hist", "n_jobs": 1})
        return original_train_model(X, y, params)

    monkeypatch.setattr(train, "train_model", fast_train_model)

    exit_code = train.main()
    assert exit_code == 0

    expected_artifacts = [
        model_dir / "xgboost_model.json",
        model_dir / "scaler.pkl",
        model_dir / "feature_importance.json",
        model_dir / "feature_names.json",
    ]

    for artifact in expected_artifacts:
        assert artifact.exists(), f"Missing artifact: {artifact.name}"

    features = captured["features"]
    target = captured["target"]

    assert not features.empty
    assert len(features) == len(target)
    assert (features.groupby("unit_id")["time_in_cycles"].min() >= train.WINDOW_SIZE).all()

    feature_names = json.loads((model_dir / "feature_names.json").read_text())
    assert feature_names == features.columns.tolist()
