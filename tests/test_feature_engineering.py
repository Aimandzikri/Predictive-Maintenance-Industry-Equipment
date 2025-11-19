import numpy as np
import pandas as pd
import pytest

from train import create_rolling_features


def test_create_rolling_features_aligns_targets():
    df = pd.DataFrame(
        {
            "unit_id": [1] * 6 + [2] * 6,
            "time_in_cycles": list(range(1, 7)) + list(range(1, 7)),
            "op_setting_1": np.linspace(0.1, 0.6, 12),
            "sensor_02": np.linspace(640.0, 645.0, 12),
            "sensor_03": np.linspace(1588.0, 1593.0, 12),
        }
    )
    target = pd.Series(np.linspace(5, 0, 12), name="RUL")

    features, aligned = create_rolling_features(df, target, window=3)

    # Expect to drop the first two cycles per engine (window-1)
    assert features.groupby("unit_id")["time_in_cycles"].min().tolist() == [3, 3]
    assert len(features) == len(aligned)

    expected_columns = [
        "unit_id",
        "time_in_cycles",
        "op_setting_1",
        "sensor_02",
        "sensor_03",
        "op_setting_1_rolling_mean",
        "op_setting_1_rolling_std",
        "sensor_02_rolling_mean",
        "sensor_02_rolling_std",
        "sensor_03_rolling_mean",
        "sensor_03_rolling_std",
    ]
    assert features.columns.tolist() == expected_columns

    # Validate rolling computation for a known window
    unit1 = features[features["unit_id"] == 1].iloc[0]
    expected_mean = df[df["unit_id"] == 1].loc[df["time_in_cycles"] <= 3, "sensor_02"].mean()
    assert unit1["sensor_02_rolling_mean"] == pytest.approx(expected_mean)
    assert unit1["sensor_02_rolling_std"] >= 0
