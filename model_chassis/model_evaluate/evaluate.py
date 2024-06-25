import inspect

import numpy as np


class AttributeErrorNoSplit(Exception):
    def __init__(self, message="cv_strategy must have a 'split' method"):
        self.message = message
        super().__init__(self.message)


class Evaluate:
    def __init__(self, cv_strategy, metrics):
        self._cv_strategy = None
        self.cv_strategy = cv_strategy  # This will call the setter and validate
        self._metrics = None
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

    def evaluate(self, X, y, pipeline):
        assert len(X) == len(
            y
        ), f"X and y should be same lenght but got {len(X)} and {len(y)}"
        results = self.run_evaluation(X, y, pipeline)
        results = self._flatten_resulst(results)
        results = self._aggregate_results(results)
        return results

    def run_evaluation(self, X, y, pipeline):
        results = []
        for _, (train_idx, test_idx) in enumerate(self.cv_strategy.split(X)):
            model = pipeline.fit(X[train_idx], y[train_idx])
            predictions = model.predict(X[test_idx])
            fold_results = {}
            for metric_name, metric_func in self.metrics.items():
                metric_value = metric_func(y[test_idx], predictions)
                fold_results[metric_name] = float(metric_value)
            results.append(fold_results)
        return results

    def _flatten_resulst(self, results):
        flattend = {}
        for fold_result in results:
            for metric_name, metric_value in fold_result.items():
                if metric_name not in flattend:
                    flattend[metric_name] = []
                flattend[metric_name].append(metric_value)
        return flattend

    def _aggregate_results(self, results):
        mean_results = {}
        for metric_name, metric_values in results.items():
            mean_results[metric_name] = sum(metric_values) / len(metric_values)
        return mean_results

    @staticmethod
    def _validate_cv_strategy(cv_strategy):
        if not hasattr(cv_strategy, "split") or not callable(
            getattr(cv_strategy, "split")
        ):
            raise AttributeErrorNoSplit()

    @staticmethod
    def _validate_metrics(metrics):
        if not isinstance(metrics, dict) or not all(
            isinstance(k, str) and callable(v) for k, v in metrics.items()
        ):
            raise TypeError(
                "metrics must be a dictionary with string keys and callable values"
            )

        for metric_name, metric_func in metrics.items():
            sig = inspect.signature(metric_func)
            params = list(sig.parameters.values())
            if len(params) < 2:
                raise ValueError(
                    f"Metric '{metric_name}' must accept at least two arguments (y, y^)"
                )

            # Optionally check for np.ndarray type annotations
            for param in params:
                if param.annotation not in [inspect.Parameter.empty, np.ndarray]:
                    raise TypeError(
                        f"Metric '{metric_name}' parameters should be of type 'np.ndarray' or unannotated"
                    )
