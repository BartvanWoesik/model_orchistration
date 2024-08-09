# Because every tuning libary has its own way of handling hyperparameters, we need to create a mold for each library.
from functools import partial
from typing import Any

import optuna
from optuna.trial import Trial

from model_chassis.data_utils.datasetbase import df
from model_chassis.model_tuning.tuning_base import TuningBase


class OptunaTuning(TuningBase):
    """
    A class for performing hyperparameter tuning using Optuna.

    Args:
        direction (str): The direction of optimization, either "maximize" or "minimize".
        pipeline_mold (PipelineMold): An instance of the PipelineMold class.
        metric (callable): The evaluation metric function.
        run_name (str): The name of the tuning run.

    Attributes:
        direction (str): The direction of optimization.
        pipeline_mold (PipelineMold): An instance of the PipelineMold class.
        metric (callable): The evaluation metric function.
        study (optuna.study.Study): The Optuna study object.

    Methods:
        objective(trial, _hyperparameters, X, y): The objective function for optimization.
        _construct_trial_name(path, param): Constructs the name for a trial parameter.
        _suggest_trial_params(values, trial, trial_name): Suggests a value for a trial parameter.
        set_trial_params(hyperparameters, trial): Sets the trial parameters for optimization.
        tune(X, y, n_trials): Performs hyperparameter tuning.

    """

    def __init__(self, direction, pipeline_mold, evaluate, metric, run_name):
        self.direction = direction
        self.pipeline_mold = pipeline_mold
        self.evaluate = evaluate
        self.metric: str = metric
        self.study = optuna.create_study(
            direction=direction, study_name=f"{run_name}_tuning)"
        )

    def objective(self, trial=None, _hyperparameters=None, X=None, y=None):
        """
        The objective function for optimization.

        Args:
            trial (optuna.trial.Trial): The Optuna trial object.
            _hyperparameters (dict): The hyperparameters to be tuned.
            X (ndarray): The input data.
            y (list): The target data.

        Returns:
            float: The score of the model.

        Raises:
            ValueError: If trial is None.

        """
        if trial is None:
            raise ValueError(
                "Trial is None, should provide a trial object. Make sure you are providing an Optuna Study."
            )

        trial_params = {}
        trial_params = self.set_trial_params(_hyperparameters, trial)
        self.pipeline_mold.create_base_config(
            self.pipeline_mold.model_config, trial_params
        )

        model = self.pipeline_mold.get_pipeline()
        score = self.evaluate.evaluate(X, y, model)
        return score[self.metric]

    def _construct_trial_name(self, path: str, param: str) -> str:
        """
        Constructs the name for a trial parameter.

        Args:
            path (str): The path of the parameter.
            param (str): The name of the parameter.

        Returns:
            str: The constructed trial parameter name.

        """
        return f"{path}__{param}"

    def _suggest_trial_params(
        self, values: dict[str, Any], trial: Trial, trial_name: str
    ) -> bool | int | str:
        """
        Suggests a value for a trial parameter.

        Args:
            values (dict): The values for the trial parameter.
            trial (optuna.trial.Trial): The Optuna trial object.
            trial_name (str): The name of the trial parameter.

        Returns:
            Any: The suggested value for the trial parameter.
        """
        if "search_space" not in values:
            return values["default_value"]

        trial_type = values["trial_type"]
        search_space = values["search_space"]

        suggest_methods = {
            "bool": lambda: trial.suggest_categorical(trial_name, [True, False]),
            "int_": lambda: trial.suggest_int(trial_name, *search_space),
            "str": lambda: trial.suggest_categorical(trial_name, search_space),
            "float": lambda: trial.suggest_float(trial_name, *search_space),
        }

        return suggest_methods.get(trial_type, lambda: values["default_value"])()

    def set_trial_params(
        self, hyperparameters: dict[str, Any], trial: Trial
    ) -> dict[str, bool | int | str]:
        """
        Sets the trial parameters for optimization.

        Args:
            hyperparameters (dict): The hyperparameters to be tuned.
            trial (optuna.trial.Trial): The Optuna trial object.

        Returns:
            dict: The trial parameters.

        """
        trial_params = {}
        for path, params in hyperparameters.items():
            for param, values in params.items():
                trial_name = self._construct_trial_name(path, param)
                trial_params[trial_name] = self._suggest_trial_params(
                    values, trial, trial_name
                )

        return trial_params

    def find_best_hyperparameters(self, X: df, y: list, n_trials: int):
        """
        Performs hyperparameter tuning.

        Args:
            X (ndarray): The input data.
            y (list): The target data.
            n_trials (int): The number of trials for optimization.

        Returns:
            dict: The best parameters found during tuning.

        """
        self.study.optimize(
            partial(
                self.objective,
                _hyperparameters=self.pipeline_mold.search_space,
                X=X,
                y=y,
            ),
            n_trials=n_trials,
        )
        return self.study.best_params
