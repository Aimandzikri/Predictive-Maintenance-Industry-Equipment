import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from app import prepare_features


def test_prepare_features_output_columns_match_expected(
    simple_engine_history, tmp_path, feature_names_path, monkeypatch
):
    temp_models = tmp_path / "models"
    temp_models.mkdir()
    feature_names_dest = temp_models / "feature_names.json"

    with open(feature_names_path) as f:
        expected_cols = json.load(f)
    with open(feature_names_dest, "w") as f:
        json.dump(expected_cols, f)

    reference = pd.DataFrame(
        np.vstack([np.linspace(0, 1, len(expected_cols)), np.ones(len(expected_cols))]),
        columns=expected_cols,
    )
    scaler = MinMaxScaler()
    scaler.fit(reference)

    import app

    monkeypatch.setattr(app, "MODEL_DIR", temp_models)

    dmatrix, current_features = prepare_features(simple_engine_history, scaler, current_cycle=5)

    assert dmatrix is not None
    assert current_features is not None
    assert list(current_features.columns) == expected_cols
    assert not current_features.isna().any().any()

    # Ensure that observed sensors retain their most recent values
    assert current_features.loc[:, "sensor_02"].iloc[0] == pytest.approx(643.0)
    assert current_features.loc[:, "sensor_03"].iloc[0] == pytest.approx(1590.0)
    assert list(dmatrix.feature_names) == expected_cols
