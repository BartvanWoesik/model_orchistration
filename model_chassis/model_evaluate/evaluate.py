import inspect
from copy import deepcopy
from functools import partial
from typing import Protocol

import pandas as pd
from omegaconf.dictconfig import DictConfig
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold


class EvaluateProtocol(Protocol):
    def evaluate(self, X, y, pipeline, *args, **kwargs):
        ...


class AttributeErrorNoSplit(Exception):
    def __init__(self, message="cv_strategy must have a 'split' method"):
        self.message = message
        super().__init__(self.message)


class Evaluate(EvaluateProtocol):
    """
    Class for evaluating machine learning models using cross-validation.

    Args:
        cv_strategy: The cross-validation strategy to use.
        metrics: A dictionary of evaluation metrics to use.

    Attributes:
        #TODO: Explain itterable behaviour of cv_strategy
        cv_strategy: The cross-validation strategy.

        metrics: The evaluation metrics.

    Methods:
        evaluate: Evaluates the model using cross-validation.
        run_evaluation: Runs the evaluation process for each fold.
        _flatten_results: Flattens the evaluation results.
        _aggregate_results: Aggregates the evaluation results.
        _validate_cv_strategy: Validates the cross-validation strategy.
        _validate_metrics: Validates the evaluation metrics.
    """

    def __init__(self, cv_strategy=KFold(random_state=42, shuffle=True), metrics=None):
        self._cv_strategy = None
        self.cv_strategy = cv_strategy  # This will call the setter and validate
        self._metrics = None
        if metrics is None:
            self.metrics = {"MAE": mean_absolute_error}
        else:
            self.metrics = metrics  # This will call the setter and validate

    @property
    def cv_strategy(self):
        return self._cv_strategy

    @cv_strategy.setter
    def cv_strategy(self, value):
        self._validate_cv_strategy(value)
        self._cv_strategy = value

    @property
    def metrics(self):
        return self._metrics

    @metrics.setter
    def metrics(self, value):
        self._validate_metrics(value)
        self._metrics = value

    def evaluate(self, X, y, pipeline, *args, **kwargs):
        """
        Evaluates the model using cross-validation.

        Args:
            X: The input features.
            y: The target labels.
            pipeline: The machine learning pipeline.

        Returns:
            The aggregated evaluation results.
        """
        assert len(X) == len(
            y
        ), f"X and y should be same length but got {len(X)} and {len(y)}"
        results = self._run_evaluation(X, y, pipeline, *args, **kwargs)
        results = self._flatten_results(results)
        results = self._aggregate_results(results)
        return results

    def _find_y_in_signature(self, signature):
        for param in signature.parameters.values():
            if param.name == "y":
                return True
        return False

    def _run_evaluation(self, X, y, pipeline, *args, **kwargs):
        """
        Runs the evaluation process for each fold.

        Args:
            X: The input features.
            y: The target labels.
            pipeline: The machine learning pipeline.

        Returns:
            The evaluation results for each fold.
        """
        results = []
        cv_signature = inspect.signature(self.cv_strategy.split)
        # We need to choose a way to get the indexes from the data
        # TODO: We can have many sort of data types
        X = pd.DataFrame(deepcopy(X))
        # split strategy can take y and groups based an the prefered cv_strategy, but should only be provided if needed
        if self._find_y_in_signature(cv_signature):
            for _, (train_idx, test_idx) in enumerate(
                self.cv_strategy.split(X, y, *args, **kwargs)
            ):
                fold_results = self._predict_and_evaluate(
                    X.loc[train_idx],
                    X.loc[test_idx],
                    y[train_idx],
                    y[test_idx],
                    pipeline,
                )
                results.append(fold_results)
        else:
            for _, (train_idx, test_idx) in enumerate(
                self.cv_strategy.split(X, *args, **kwargs)
            ):
                fold_results = self._predict_and_evaluate(
                    X.loc[train_idx],
                    X.loc[test_idx],
                    y[train_idx],
                    y[test_idx],
                    pipeline,
                )
                results.append(fold_results)
        return results

    def _predict_and_evaluate(self, X_train, X_test, y_train, y_test, pipeline):
        predictions = self._fit_predict(X_train, X_test, y_train, pipeline)
        fold_results = self.get_metric_results(y_test, predictions)
        return fold_results

    def get_metric_results(self, y, pred):
        """
        Get the evaluation results for each metric.

        Args:
            y: The target labels.
            pred: The predicted labels.

        Returns:
            The evaluation results for each metric.
        """
        results = {}
        for metric_name, metric_func in self.metrics.items():
            results[metric_name] = float(metric_func(y, pred))
        return results

    def _fit_predict(self, X_train, X_test, y, pipeline):
        """
        Fits the pipeline to the training data and predicts the labels for the input data.

        Parameters:
            X (array-like): The input features.
            y (array-like): The target labels.
            pipeline (object): The pipeline object to fit and predict with.

        Returns:
            array-like: The predicted labels for the input data.
        """
        pipeline.fit(X_train, y)
        return pipeline.predict(X_test)

    def _flatten_results(self, results):
        """
        Flattens the evaluation results.

        Args:
            results: The evaluation results for each fold.

        Returns:
            The flattened evaluation results.
        """
        flattened = {}
        for fold_result in results:
            for metric_name, metric_value in fold_result.items():
                if metric_name not in flattened:
                    flattened[metric_name] = []
                flattened[metric_name].append(metric_value)
        return flattened

    def _aggregate_results(self, results):
        """
        Aggregates the evaluation results.

        Args:
            results: The flattened evaluation results.

        Returns:
            The aggregated evaluation results.
        """
        mean_results = {}
        for metric_name, metric_values in results.items():
            mean_results[metric_name] = sum(metric_values) / len(metric_values)
        return mean_results

    @staticmethod
    def _validate_cv_strategy(cv_strategy):
        """
        Validates the cross-validation strategy.

        Args:
            cv_strategy: The cross-validation strategy.

        Raises:
            AttributeErrorNoSplit: If the cv_strategy does not have a 'split' method.
        """
        if isinstance(cv_strategy, str):
            raise AttributeErrorNoSplit()
        if not hasattr(cv_strategy, "split") or not callable(
            getattr(cv_strategy, "split")
        ):
            raise AttributeErrorNoSplit()

    @classmethod
    def _validate_metrics(cls, metrics):
        """
        Validates the evaluation metrics.

        Args:
            metrics: The evaluation metrics.

        Raises:
            TypeError: If metrics is not a dictionary with string keys and callable values.
            ValueError: If a metric does not accept at least two arguments.
            TypeError: If a metric parameter is not of type 'np.ndarray' or unannotated.
        """
        cls._validate_metrics_dict(metrics)
        cls._validate_metrics_arguments(metrics)

    @staticmethod
    def _validate_metrics_dict(metrics):
        if not isinstance(metrics, dict | DictConfig) or not all(
            isinstance(k, str) and (callable(v) or isinstance(v, partial))
            for k, v in metrics.items()
        ):
            raise TypeError(
                "metrics must be a dictionary with string keys and callable values"
            )

    @staticmethod
    def _validate_metrics_arguments(metrics):
        for metric_name, metric_func in metrics.items():
            sig = inspect.signature(metric_func)
            params = list(sig.parameters.values())
            if len(params) < 2:
                raise ValueError(
                    f"Metric '{metric_name}' must accept at least two arguments (y, y^)"
                )
