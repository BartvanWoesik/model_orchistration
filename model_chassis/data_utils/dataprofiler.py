import pandas as pd

from model_chassis.data_utils.datasetbase import Dataset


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

    def __init__(self, dataset: Dataset) -> None:
        """
        Initialize a DataProfiler object.

        Args:
            dataset (Dataset): The dataset to be profiled.

        Returns:
            None
        """
        self.dataset = dataset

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
                self.dataset.data[col].mean()
                if self.dataset.data[col].dtype.name != "bool"
                else None
                for col in self.dataset.columns
            ],
            "Min": [
                self.dataset.data[col].min()
                if self.dataset.data[col].dtype.name != "bool"
                else None
                for col in self.dataset.columns
            ],
            "25th Percentile": [
                self.dataset.data[col].quantile(0.25)
                if self.dataset.data[col].dtype.name != "bool"
                else None
                for col in self.dataset.columns
            ],
            "Median": [
                self.dataset.data[col].median()
                if self.dataset.data[col].dtype.name != "bool"
                else None
                for col in self.dataset.columns
            ],
            "75th Percentile": [
                self.dataset.data[col].quantile(0.75)
                if self.dataset.data[col].dtype.name != "bool"
                else None
                for col in self.dataset.columns
            ],
            "Max": [
                self.dataset.data[col].max()
                if self.dataset.data[col].dtype.name != "bool"
                else None
                for col in self.dataset.columns
            ],
        }
        return pd.DataFrame(summary)
