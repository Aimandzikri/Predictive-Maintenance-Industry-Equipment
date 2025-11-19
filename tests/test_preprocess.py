import pandas as pd

from preprocess import calculate_rul, remove_constant_columns


def test_calculate_rul_without_cap():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2],
            "time_in_cycles": [1, 2, 3, 1, 2],
        }
    )

    result = calculate_rul(df)

    expected = pd.Series([2, 1, 0, 1, 0], dtype=int)
    pd.testing.assert_series_equal(result.reset_index(drop=True), expected)


def test_calculate_rul_with_cap():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2],
            "time_in_cycles": [1, 2, 3, 1, 2],
        }
    )

    result = calculate_rul(df, rul_cap=1)

    assert result.max() == 1
    assert result.tolist() == [1, 1, 0, 1, 0]


def test_remove_constant_columns(sample_dataframe):
    filtered_df, removed = remove_constant_columns(sample_dataframe)

    assert set(removed) == {"constant_col", "sensor_01"}
    assert "constant_col" not in filtered_df.columns
    assert set(filtered_df.columns) == {
        "unit_id",
        "time_in_cycles",
        "sensor_02",
        "sensor_03",
    }
