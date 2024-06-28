# Because every tuning libary has its own way of handling hyperparameters, we need to create a mold for each library.
from functools import partial

import optuna
from numpy import ndarray

from model_chassis.model_tuning.tuning_base import TuningBase


class OptunaTuning(TuningBase):
    def __init__(self, direction, pipeline_mold, metric, run_name):
        self.direction = direction
        self.pipeline_mold = pipeline_mold
        self.metric = metric
        self.study = optuna.create_study(
            direction="maximize", study_name=f"{run_name}_tuning)"
        )

    def objective(self, trial=None, _hyperparameters=None, X=None, y=None):
        if trial is None:
            raise ValueError(
                "Trial is None, should provide a trial object. Make sure your providing a Optuna Study."
            )

        trial_params = {}
        trial_params = self.set_trial_params(_hyperparameters, trial)
        self.pipeline_mold.create_base_config(
            self.pipeline_mold.model_config, trial_params
        )

        model = self.pipeline_mold.get_pipeline()
        model.fit(X, y)
        pred = model.predict(X)
        score = self.metric(y, pred)
        return score

    def _construct_trial_name(self, path, param):
        return f"{path}__{param}"

    def _suggest_trial_params(self, values, trial, trial_name):
        if values["trial_type"] == "bool":
            trial_param = trial.suggest_categorical(trial_name, [True, False])
        elif values["trial_type"] == "int_":
            trial_param = trial.suggest_int(trial_name, *values["search_space"])

        elif values["trial_type"] == "str":
            trial_param = trial.suggest_categorical(trial_name, values["search_space"])
        else:
            trial_param = values["default_value"]

        return trial_param

    def set_trial_params(self, hyperparameters, trial=None):
        trial_params = {}
        for path, params in hyperparameters.items():
            for param, values in params.items():
                trial_name = self._construct_trial_name(path, param)
                trial_params[trial_name] = self._suggest_trial_params(
                    values, trial, trial_name
                )

        return trial_params

    def tune(self, X: ndarray, y: list, n_trials: int):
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
