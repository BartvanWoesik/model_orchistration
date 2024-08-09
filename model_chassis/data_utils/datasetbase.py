from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Protocol, Self, Union

import pandas as pd
from numpy import ndarray


class df(Protocol):
    columns: Any

    def __getitem__(self, key: Any) -> Any:
        ...

    def __setitem__(self, key: Any, value: Any) -> None:
        ...


class DataBase(ABC):
    @abstractmethod
    def get_columns_names(self) -> list[str]:
        pass

    @abstractmethod
    def get_columns_by_name(self, columns: list[str] | str) -> Self:
        pass

    @abstractmethod
    def drop_columns(self, columns: list[str] | None) -> Self:
        pass

    @abstractmethod
    def get_size(self) -> tuple[int, int]:
        pass

    @abstractmethod
    def get_indexes(self, indexes):
        pass


class DatasetProtocol(Protocol):
    data_splitter: Any
    target_column: str
    name: str
    _is_data_splitted: bool
    data: df
    splits: dict[str, list[bool]]

    def __init__(
        self,
        data: Any,
        data_splitter=None,
        target_column: str = "y",
        name: str = "dataset",
        splits_columns: Optional[list[str]] = None,
    ) -> None:
        ...

    @property
    def X(self):
        ...

    @property
    def y(self):
        ...

    @property
    def columns(self) -> list[str]:
        ...

    @property
    def features(self) -> list[str]:
        ...

    @property
    def shape(self) -> tuple[int, int]:
        ...

    def load_split(
        self,
        split: str,
        return_X_y: bool = False,
        sample_n_rows: Optional[int] = None,
        random_state: int = 36,
    ) -> Union[tuple[pd.DataFrame, ndarray], Any]:
        ...

    @classmethod
    def create_from_pipeline(
        cls,
        data_loading_function: Callable[[], Any],
        data_pipeline=None,
        data_splitter=None,
        target_column="y",
        name: str = "dataset",
        splits_columns=None,
    ) -> "DatasetProtocol":
        ...
