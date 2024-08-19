import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from model_chassis.data_utils.dataset import Dataset, PandasData, PolarsData


@pytest.fixture
def dataset():
    # Create a sample dataset
    data = pd.DataFrame(
        {
            "feature1": [1, 2, 3, 4, 5],
            "feature2": [6, 7, 8, 9, 10],
            "target": [11, 12, 13, 14, 15],
            "train": [1, 1, 1, 0, 0],
            "test": [0, 0, 0, 1, 1],
        }
    )
    data = PandasData(data)
    return Dataset(data=data, target_column="target", splits_columns=["train", "test"])


@pytest.fixture
def polars_dataset():
    # Create a sample dataset
    data = pl.DataFrame(
        {
            "feature1": [1, 2, 3, 4, 5],
            "feature2": [6, 7, 8, 9, 10],
            "target": [11, 12, 13, 14, 15],
            "train": [1, 1, 1, 0, 0],
            "test": [0, 0, 0, 1, 1],
        }
    )
    data = PolarsData(data)
    return Dataset(
        data=data,
        target_column="target",
        splits_columns=["train", "test"],
        dataformat=PolarsData,
    )


class TestDataset:
    def test_X_pandas(self, dataset):
        # Test the X property with Pandas DataFrame
        expected_X = pd.DataFrame(
            {"feature1": [1, 2, 3, 4, 5], "feature2": [6, 7, 8, 9, 10]}
        )
        np.testing.assert_array_equal(dataset.X.values, expected_X.values)

    def test_X_polars(self, polars_dataset):
        # Test the X property with Polars DataFrame
        expected_X = pl.DataFrame(
            {
                "feature1": [1, 2, 3, 4, 5],
                "feature2": [6, 7, 8, 9, 10],
            }
        )
        assert_frame_equal(expected_X, polars_dataset.X)

    def test_y_pandas(self, dataset):
        # Test the y property with Pandas DataFrame
        expected_y = np.array([11, 12, 13, 14, 15])
        np.testing.assert_array_equal(dataset.y, expected_y)

    def test_y_polars(self, polars_dataset):
        # Test the y property with Polars DataFrame
        expected_y = pl.Series([11, 12, 13, 14, 15])
        np.testing.assert_array_equal(polars_dataset.y, expected_y)

    def test_columns_pandas(self, dataset):
        # Test the columns property with Pandas DataFrame
        expected_columns = ["feature1", "feature2", "target", "train", "test"]
        assert dataset.columns == expected_columns

    def test_columns_polars(self, polars_dataset):
        # Test the columns property with Polars DataFrame
        expected_columns = ["feature1", "feature2", "target", "train", "test"]
        assert polars_dataset.columns == expected_columns

    def test_features_pandas(self, dataset):
        # Test the features property with Pandas DataFrame
        expected_columns = ["feature1", "feature2"]
        assert dataset.features == expected_columns

    def test_features_polars(self, polars_dataset):
        # Test the features property with Polars DataFrame
        expected_columns = ["feature1", "feature2"]
        assert polars_dataset.features == expected_columns

    def test_shape_pandas(self, dataset):
        # Test the shape property with Pandas DataFrame
        expected_shape = (5, 5)
        assert dataset.shape == expected_shape

    def test_shape_polars(self, polars_dataset):
        # Test the shape property with Polars DataFrame
        expected_shape = (5, 5)
        assert polars_dataset.shape == expected_shape
