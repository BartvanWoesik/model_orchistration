from abc import ABC, abstractmethod
from typing import Any, Callable

from numpy import ndarray

from model_chassis.model_pipeline.pipelinemold import PipelineMold


class TuningBase(ABC):
    study: Any
    # We need to create new pipelines on the fly for every trial
    pipeline_mold: PipelineMold
    direction: str
    metric: Callable

    @abstractmethod
    def __init__(self, direction, pipeline_mold, metric, run_name) -> None:
        pass

    # The major tuning libraries need an objective function to optimize
    @abstractmethod
    def objective(self, hyperparameters, X, y):
        pass

    # Every tuning library has its own way of handling hyperparameters
    @abstractmethod
    def set_trial_params(self, hyperparameters, trial):
        pass

    @abstractmethod
    def find_best_hyperparameters(self, X: ndarray, y: list, n_trials: int):
        pass
