import contextlib
import sys
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="session", autouse=True)
def add_src_to_path():
    project_root = Path(__file__).resolve().parents[1]
    src_path = project_root / "src"
    sys.path.insert(0, str(src_path))
    yield
    with contextlib.suppress(ValueError):
        sys.path.remove(str(src_path))


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def small_processed_path(fixtures_dir: Path) -> Path:
    return fixtures_dir / "train_processed_small.csv"


@pytest.fixture(scope="session")
def feature_names_path(fixtures_dir: Path) -> Path:
    return fixtures_dir / "feature_names_small.json"


@pytest.fixture
def small_processed_df(small_processed_path: Path) -> pd.DataFrame:
    return pd.read_csv(small_processed_path)


@pytest.fixture
def simple_engine_history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 1, 1],
            "time_in_cycles": [1, 2, 3, 4, 5],
            "sensor_02": [640.0, 641.5, 642.0, 642.5, 643.0],
            "sensor_03": [1588.0, 1588.5, 1589.0, 1589.5, 1590.0],
            "true_rul": [5, 4, 3, 2, 1],
        }
    )


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2, 2],
            "time_in_cycles": [1, 2, 3, 1, 2, 3],
            "sensor_01": [518.67, 518.67, 518.67, 518.67, 518.67, 518.67],
            "sensor_02": [642.0, 642.5, 643.0, 641.5, 642.0, 642.5],
            "sensor_03": [1590.0, 1590.2, 1590.5, 1589.5, 1589.8, 1590.0],
            "constant_col": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
