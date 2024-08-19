# This modelorchestrator should have the functionality of a facade. In a train script this should be the only thing you need to traint the model
# This is import to have a clean train / tune script
# For understanding the problem and finetuning the model, the user should be able to look at the different parts of the model, but for training the model
import json
import pickle
from copy import deepcopy
from typing import Any, Protocol, Type

from omegaconf.dictconfig import DictConfig

from model_chassis.data_utils.datasetbase import df
from model_chassis.model_evaluate.evaluate import Evaluate, EvaluateProtocol
from model_chassis.model_pipeline import ParamCollector
from model_chassis.model_pipeline.paramcollect import ParamCollectorBase
from model_chassis.model_pipeline.pipeline import ModelPipelineBase
from model_chassis.model_tuning.tuning_base import TuningBase
from model_chassis.utils import get_git_commit_message


class PipeilneMoldProtocol(Protocol):
    model_config: dict[str, Any] | DictConfig
    hyperparameters: dict[str, Any]

    def __init__(self, config, collector: ParamCollectorBase):
        ...

    def create_base_config(
        self, config: dict[str, Any] | DictConfig, new_values: dict[str, Any], path=""
    ) -> dict[str, Any]:
        ...

    def get_pipeline(self) -> ModelPipelineBase:
        ...


class ModelOrchestrator:
    """
    Class representing the model orchestrator.

    Args:
        cfg (dict[str, Any]): Configuration dictionary.
        collector (ParamCollectorBase): Parameter collector object.
        run_name (str): Name of the run.
        tune_strategy (callable): Callable object representing the tuning strategy.
        evaluator (callable): Callable object representing the evaluator.

    Attributes:
        metadata (dict): Metadata dictionary.
        collector (ParamCollectorBase): Parameter collector object.
        cfg (dict[str, Any]): Configuration dictionary.
        pipemold (PipelineMold): Pipeline mold object.
        pipeline (Pipeline): Pipeline object.

    """

    def __init__(
        self,
        cfg: dict[str, Any],
        run_name: str,
        tune_strategy: Type[TuningBase],
        pipemold: Type[PipeilneMoldProtocol],
        evaluator: EvaluateProtocol = Evaluate(),
        collector: ParamCollectorBase = ParamCollector(),
        tune_direction: str = "maximize",
        tune_metric: str = "MAE",
        features: list[str] | None = None,
    ) -> None:
        assert (
            tune_metric in evaluator.metrics.keys()
        ), "Evaluator should contain metric to perform tuning on "
        self.cfg: dict = cfg
        self.collector: ParamCollectorBase = collector

        self.pipemold: PipeilneMoldProtocol = pipemold(deepcopy(cfg), self.collector)
        self.pipeline: ModelPipelineBase = self.pipemold.get_pipeline()
        self.evaluator: EvaluateProtocol = evaluator
        self.tune_strategy = tune_strategy(
            tune_direction, self.pipemold, evaluator, tune_metric, run_name
        )
        self.features = features
        self.run_name: str = run_name
        self._is_tuned = False
        self._best_params = None
        self.create_meta_data()

    def store_model(self, filemame: str) -> None:
        """
        Store the model.

        This method saves the pipeline object.

        """
        self.pipeline.store_model_as_pickle(filemame)

    def create_meta_data(self):
        """
        Create metadata for the model.

        This method sets the hyperparameters and pipeline steps in the metadata dictionary.

        """
        self.metadata = ModelMetaData(
            self.run_name,
            self.pipeline.stepnames,
            self.pipemold.hyperparameters,
        )

    def _fit(self, X: df, y: list) -> None:
        """
        Fit the model.

        Args:
            X (array-like): The input data.
            y (array-like): The target values.

        """
        if self.features is not None:
            X = X[self.features]
        self.pipeline.fit(X, y)
        self.metrics = self.evaluator.evaluate(X, y, self.pipeline)

    def fit_with_default_params(self, X: df, y: list) -> dict[str, float]:
        """
        Fit the model with default parameters.

        Args:
            X (array-like): The input data.
            y (array-like): The target values.

        Returns:
            dict: The evaluation metrics.

        """
        self.pipemold.create_base_config(
            self.pipemold.model_config, self.pipemold.hyperparameters
        )
        self.pipeline = self.pipemold.get_pipeline()
        self._fit(X, y)
        return self.metrics

    def fit_with_best_params(self, X: df, y: list) -> dict[str, float]:
        """
        Fit the model with the best parameters.

        Args:
            X (array-like): The input data.
            y (array-like): The target values.

        Returns:
            dict: The evaluation metrics.

        Raises:
            ValueError: If the model has not been tuned yet.

        """
        if not self._is_tuned:
            raise ValueError(
                "Model has not been tuned yet. Call the tune method first."
            )
        self.pipemold.create_base_config(self.pipemold.model_config, self.best_params)
        self.pipeline = self.pipemold.get_pipeline()
        self._fit(X, y)
        return self.metrics

    def __str__(self) -> str:
        match self.metadata:
            case {}:
                self.create_meta_data()

        seperator = "\t|\t"

        # Start with a header
        table_str = "Attribute" + seperator + "Value\n" + "-" * 70 + "\n"

        # Iterate over items and add them to the string
        for key, value in self.metadata.items():
            table_str += f"{key}{seperator}{value}\n"

        return table_str

    def construct_full_param_space(self) -> dict[str, dict | list]:
        """
        Construct the full parameter space.

        Returns:
            dict: The full parameter space.

        """
        return self.collector.get_hyperparameter_space(self.cfg)

    def store_model_meta_data(self) -> None:
        """
        Store the model metadata.

        This method saves the metadata dictionary to a JSON file.

        """
        self.metadata.store()

    def store_model_pipeline(self) -> None:
        """
        Store the model pipeline.

        This method saves the pipeline object to a pickle file.

        """
        with open("pipeline.pkl", "wb") as f:
            pickle.dump(self.pipeline, f)

    def tune(self, X: df, y: list, n_trials: int = 1000, **kwargs) -> None:
        """
        Tune the model.

        Args:
            X (array-like): The input data.
            y (array-like): The target values.
            n_trials (int, optional): Number of tuning trials. Defaults to 1000.

        """
        self._best_params = self.tune_strategy.find_best_hyperparameters(
            X, y, n_trials, **kwargs
        )
        self._is_tuned = True

    @property
    def best_params(self):
        """
        Get the best parameters.

        Returns:
            dict: The best parameters.

        Raises:
            ValueError: If the model has not been tuned yet.

        """
        if self._is_tuned:
            return self._best_params
        else:
            raise ValueError(
                "Model has not been tuned yet. Call the tune method first."
            )


class ModelMetaData(dict):
    """
    Represents metadata for a model.

    Args:
        run_name (str): The name of the model run.
        step_names (str): The names of the pipeline steps.
        hyperparameters (dict): The hyperparameters of the model.

    Attributes:
        run_name (str): The name of the model run.
        commit_message (str): The commit message from the Git repository.
        pipeline_steps (str): The names of the pipeline steps.
        hyperparameters (dict): The hyperparameters of the model.
    """

    def __init__(self, run_name: str, step_names: str, hyperparameters: dict):
        self["run_name"] = run_name
        self["commit_message"] = get_git_commit_message()
        self["pipeline_steps"] = step_names
        self["hyperparameters"] = hyperparameters

    def store(self):
        """
        Stores the metadata in a JSON file named "metadata.json".
        """
        with open("metadata.json", "w") as f:
            json.dump(self, f, indent=4)
