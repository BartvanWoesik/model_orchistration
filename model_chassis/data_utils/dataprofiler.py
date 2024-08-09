from typing import Any, Protocol

import pandas as pd


class DatasetProtocol(Protocol):
    data: pd.DataFrame
    columns: list[str]


class DataProfiler:
    """
    A class for profiling a dataset.

    This class provides functionality for profiling a dataset, including generating summary statistics and visualizations.

    Attributes:
        dataset: The dataset to be profiled.

    Methods:
        summary: Generate a summary of the dataset.
        visualize: Visualize the dataset.
    """

    def __init__(self, dataset: DatasetProtocol, target_column: str) -> None:
        """
        Initialize a DataProfiler object.

        Args:
            dataset (Dataset): The dataset to be profiled.

        Returns:
            None
        """
        self.dataset: DatasetProtocol = dataset
        self.target_column: str = target_column

    def _get_stat(self, col: str, stat_func: Any, default: Any = None) -> Any:
        if self.dataset.data[col].dtype.name not in ["bool", "object"]:
            return stat_func(self.dataset.data[col])
        return default

    def _get_correlation(self, col: str, method: str) -> Any:
        if self.dataset.data[col].dtype.name not in ["bool", "object"]:
            return self.dataset.data[col].corr(
                self.dataset.data[self.target_column], method=method
            )
        return None

    def summary(self) -> pd.DataFrame:
        """
        Generate a summary of the dataset.

        Returns:
            pd.DataFrame: A summary of the dataset.
        """
        summary = {
            "Feature": self.dataset.columns,
            "Type": [self.dataset.data[col].dtype.name for col in self.dataset.columns],
            "Missing Values": [
                self.dataset.data[col].isnull().sum() for col in self.dataset.columns
            ],
            "Unique Values": [
                self.dataset.data[col].nunique() for col in self.dataset.columns
            ],
            "Mean": [
                self._get_stat(col, lambda x: x.mean()) for col in self.dataset.columns
            ],
            "Standard Deviation": [
                self._get_stat(col, lambda x: x.std()) for col in self.dataset.columns
            ],
            "Number of Points > 3 Std": [
                self._get_stat(col, lambda x: (x > (x.mean() + 3 * x.std())).sum())
                for col in self.dataset.columns
            ],
            "Number of Points < -3 Std": [
                self._get_stat(col, lambda x: (x < (x.mean() - 3 * x.std())).sum())
                for col in self.dataset.columns
            ],
            "Min": [
                self._get_stat(col, lambda x: x.min()) for col in self.dataset.columns
            ],
            "Correlation Pearson": [
                self._get_correlation(col, "pearson") for col in self.dataset.columns
            ],
            "Correlation Kendall": [
                self._get_correlation(col, "kendall") for col in self.dataset.columns
            ],
            "Correlation Spearman": [
                self._get_correlation(col, "spearman") for col in self.dataset.columns
            ],
            "25th Percentile": [
                self._get_stat(col, lambda x: x.quantile(0.25))
                for col in self.dataset.columns
            ],
            "Median": [
                self._get_stat(col, lambda x: x.median())
                for col in self.dataset.columns
            ],
            "75th Percentile": [
                self._get_stat(col, lambda x: x.quantile(0.75))
                for col in self.dataset.columns
            ],
            "Max": [
                self._get_stat(col, lambda x: x.max()) for col in self.dataset.columns
            ],
            "Cardinality": [
                self.dataset.data[col].nunique()
                if self.dataset.data[col].dtype.name == "object"
                else None
                for col in self.dataset.columns
            ],
            "Most Occurring Words": [
                self.dataset.data[col].value_counts().index[0]
                if self.dataset.data[col].dtype.name == "object"
                else None
                for col in self.dataset.columns
            ],
        }
        return pd.DataFrame(summary)
