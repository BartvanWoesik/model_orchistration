from abc import ABC, abstractmethod
from typing import Self

from numpy import ndarray


class BaseModelStep(ABC):
    @abstractmethod
    def fit(self, X: ndarray, y: list) -> Self:
        pass
