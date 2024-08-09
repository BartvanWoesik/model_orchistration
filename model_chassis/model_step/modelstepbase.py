from abc import ABC, abstractmethod
from typing import Self

from model_chassis.data_utils.datasetbase import df


class BaseModelStep(ABC):
    @abstractmethod
    def fit(self, X: df, y: list) -> Self:
        pass
