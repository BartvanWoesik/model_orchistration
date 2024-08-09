import pandas as pd
import pytest

from model_chassis.data_utils import Dataset, PandasData
from model_chassis.data_utils.dataprofiler import DataProfiler


@pytest.fixture
def dataset():
    data = pd.DataFrame(
        {
            "col1": [1, 2, 3, 4, 5],
            "col2": ["a", "b", "c", "d", "e"],
            "col3": [True, False, True, False, True],
        }
    )
    return Dataset(data=PandasData.create_data(data), target_column="col1")


class TestDataProfiler:
    def test_data_profiler_summary(self, dataset):
        profiler = DataProfiler(dataset=dataset, target_column="col1")
        summary = profiler.summary()
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 3  # Number of columns in the dataset
        assert "Feature" in summary.columns
        assert "Type" in summary.columns
        assert "Missing Values" in summary.columns
        # Add more assertions for other columns in the summary

    def test_data_profiler_summary_with_missing_values(self, dataset):
        dataset.data.loc[0, "col1"] = None
        profiler = DataProfiler(dataset=dataset, target_column="col1")
        summary = profiler.summary()
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 3  # Number of columns in the dataset
        assert "Feature" in summary.columns
        assert "Type" in summary.columns
        assert "Missing Values" in summary.columns
        # Add more assertions for other columns in the summary

    def test_data_profiler_summary_with_object_columns(self, dataset):
        dataset.data["col2"] = dataset.data["col2"].astype("object")
        profiler = DataProfiler(dataset=dataset, target_column="col1")
        summary = profiler.summary()
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 3  # Number of columns in the dataset
        assert "Feature" in summary.columns
        assert "Type" in summary.columns
        assert "Missing Values" in summary.columns
        # Add more assertions for other columns in the summary
