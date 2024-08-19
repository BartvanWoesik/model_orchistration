from functools import reduce
from typing import Any, Callable, Self

import pandas as pd
import polars as pl
from numpy import ndarray

from model_chassis.data_utils.datasetbase import DataBase


class PandasData(DataBase, pd.DataFrame):
    @classmethod
    def create_data(cls, data):
        return cls(data)

    def get_columns_names(self) -> list[str]:
        return list(self.df.columns)

    def get_columns_by_name(self, columns: list[str] | str):
        if isinstance(columns, str):
            return self[columns]
        if isinstance(columns, list):
            return self.create_data(self[columns])

    def drop_columns(self, columns: list[str] | None) -> Self:
        return self.create_data(self.drop(columns=columns))

    def get_size(self) -> tuple[int, int]:
        return self.shape

    def get_indexes(self, indexes) -> Self:
        return self.create_data(self[indexes])


class PolarsData(DataBase, pl.DataFrame):
    @classmethod
    def create_data(cls, data) -> Self:
        return cls(data)

    def get_columns_names(self) -> list[str]:
        return self.columns

    def get_columns_by_name(self, columns: list[str] | str):
        if isinstance(columns, str):
            return self[columns]

        if isinstance(columns, list):
            return self.create_data(self[columns])

    def drop_columns(self, columns: list[str] | None) -> Self:
        all_columns: list[str] = self.get_columns_names()
        if columns is None:
            return self
        selected_coluns = [col for col in all_columns if col not in columns]
        return self.create_data(self.select(selected_coluns))

    def get_size(self) -> tuple[int, int]:
        return (self.height, self.width)

    def get_indexes(self, indexes) -> Self:
        return self.create_data(self.filter(indexes))


class Dataset(dict):
    """
    A class representing a dataset.

    This class extends the built-in `dict` class and provides additional functionality for working with datasets.

    Attributes:
        data_splitter: An optional data splitter object used to split the data into train and test sets.
        target_column: The name of the target column in the data.
        name: The name of the dataset.
        _is_data_splitted: A flag indicating whether the data has been split.
        data: The input data for the dataset.
        _X: The feature matrix X.
        _y: The target variable array.
        splits: A dictionary containing the splits of the dataset.

    Methods:
        X: Returns the feature matrix X.
        y: Returns the target variable array.
        columns: Returns the list of column names.
        shape: Returns the shape of the feature matrix X.
        _split_data: Splits the data into train and test sets.
        _run_checks: Runs checks on the splits to ensure data integrity.
        load_split: Loads a specific split of the dataset.
        load_train_test: Loads the training and testing data splits from the dataset.
        create_from_pipeline: Creates a dataset from a data loading function and optional data pipeline.
        create_from_splits: Creates a dataset from splits.
    """

    def __init__(
        self,
        data: DataBase,
        data_splitter=None,
        target_column: str = "y",
        name: str = "dataset",
        splits_columns: list[str] | None = None,
        transform_function: list[Callable[[Any], Any]] | None = None,
        dataformat=PandasData,
    ) -> None:
        """
        Initialize a Dataset object.

        Args:
            data (pd.DataFrame): The input data for the dataset.
            data_splitter (optional): An optional data splitter object used to split the data into train and test sets.
            target_column (str): The name of the target column in the data.
            name (str): The name of the dataset.

        Returns:
            None
        """

        self.data_splitter = data_splitter
        self.target_column = target_column
        self.splits_columns = splits_columns
        self.name = name
        if transform_function is not None:
            self.data_pipeline = self._composite_function(transform_function)
            self.data: DataBase = dataformat(self.data_pipeline(data))
        else:
            self.data = dataformat(data)
        self._is_data_splitted = False

        self._split_data()
        super().__init__(self.splits)

    def __str__(self):
        table = []
        for key, indexes in self.splits.items():
            size = sum(indexes)
            table.append([key, size])
        headers = ["Split", "Size"]
        table_str = ""
        table_str += f"{headers[0]:<10} {headers[1]:<10}\n"
        table_str += "-" * 20 + "\n"
        for row in table:
            table_str += f"{row[0]:<10} {row[1]:<10}\n"

        available_columns = self.columns
        table_str += "\nAvailable Columns:\n"
        for column in available_columns:
            table_str += f"{column} ({self.data[column].dtype.name})\n"
        return table_str

    @property
    def X(self) -> DataBase:
        """
        Returns the feature matrix X.

        Returns:
            pd.DataFrame: The feature matrix X.
        """
        return self["ALL"][0]

    @property
    def y(self) -> ndarray:
        """
        Returns the target variable array.

        Returns:
            ndarray: The target variable array.
        """
        return self["ALL"][1]

    @property
    def columns(self):
        """
        Returns a list of column names in the dataset.

        Returns:
            list: A list of column names.
        """
        return list(self.data.columns)

    @property
    def features(self):
        """
        Returns a list of features in the dataset.

        The features are determined by excluding the columns in `splits_columns` and `target_column`
        from the list of all columns in the dataset.

        Returns:
            list: A list of feature column names.
        """
        support_columns = self.splits_columns + [self.target_column]
        all_columns = list(self.data.columns)
        return [col for col in all_columns if col not in support_columns]

    @property
    def shape(self):
        """
        Returns the shape of the dataset.

        Returns:
            tuple: A tuple representing the shape of the dataset.
        """
        return self.data.get_size()

    def _split_data(self) -> None:
        """
        Split the data into train and test sets.

        This method splits the data into train and test sets based on the provided data splitter.
        If no data splitter is provided, it assumes all the data is the train set.

        Returns:
            None
        """
        self.splits = {}
        self.splits["ALL"] = [True] * self.data.get_size()[0]
        if self.splits_columns is not None:
            for column in self.splits_columns:
                self.splits[column] = list(self.data.get_columns_by_name(column) == 1)

        self._is_data_splitted = True
        self._run_checks()

    def __getitem__(self, key: Any) -> Any:
        """
        Retrieve an item from the dataset.

        Args:
            key (Any): The key used to retrieve the item.

        Returns:
            Any: The item corresponding to the given key.
        """
        indexes = super().__getitem__(key)
        if self.splits_columns is not None:
            data = self.data.drop_columns(columns=self.splits_columns)
        else:
            data = self.data
        return (
            data.get_indexes(indexes).drop_columns(columns=self.target_column),
            data.get_indexes(indexes).get_columns_by_name(self.target_column),
        )

    def _run_checks(self) -> None:
        """
        Run checks on the splits of the dataset.

        Raises:
            AssertionError: If any of the splits is None, not a list, or empty.
        """
        for split_name, indexes in self.splits.items():
            assert indexes is not None, f"Split '{split_name}' is None"
            assert isinstance(indexes, list), f"Split '{split_name}' is not a list"
            assert len(indexes) != 0, f"Split '{split_name}' is empty"

    def __iter__(self):
        self._iter_keys = iter(self.keys())
        return self

    def __next__(self):
        key = next(self._iter_keys)
        return key, (self[key][0], self[key][1])

    @classmethod
    def create_from_pipeline(
        cls,
        data_loading_function: Callable[[], DataBase],
        data_pipeline=None,
        target_column="y",
        name: str = "dataset",
        splits_columns: list[str] | None = None,
    ):
        """
        Create a dataset from a data loading function and optional data pipeline.

        Args:
            cls: The class of the dataset.
            data_loading_function: A function that loads the data and returns a pandas DataFrame.
            data_pipeline: An optional data pipeline to apply to the loaded data.
            data_splitter: An optional data splitter to split the data into train and test sets.
            target_column: The name of the target column in the dataset.
            name: The name of the dataset.

        Returns:
            An instance of the dataset class.

        """
        data: DataBase = data_loading_function()
        if data_pipeline:
            data = data_pipeline.apply(data)
        return cls(
            data=data,
            target_column=target_column,
            name=name,
            splits_columns=splits_columns,
        )

    def _composite_function(self, *func):
        """
        Composes multiple functions into a single function.

        Args:
            *func: Variable number of functions to be composed.

        Returns:
            A function that represents the composition of the input functions.
        """
        # We need to reverse the order of the functions to get the correct order of execution
        func_tup = tuple(func[0][::-1])

        def compose(f, g):
            return lambda x: f(g(x))

        return reduce(compose, func_tup, lambda x: x)
