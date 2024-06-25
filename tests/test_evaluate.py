import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from model_chassis.model_evaluate.evaluate import AttributeErrorNoSplit, Evaluate


@pytest.fixture
def cv_strategy():
    return KFold()


@pytest.fixture
def metrics():
    return {"accuracy": accuracy_score}


@pytest.fixture
def evaluate(cv_strategy, metrics):
    return Evaluate(cv_strategy, metrics)


@pytest.fixture
def pipeline():
    return Pipeline([("classifier", LogisticRegression())])


class TestEvaluate:
    def test_evaluate(self, evaluate, train_data, pipeline):
        X, y = train_data

        results = evaluate.evaluate(X, y, pipeline)
        assert isinstance(results, dict)
        assert "accuracy" in results
        assert isinstance(results["accuracy"], float)

    def test_evaluate_with_invalid_cv_strategy(self, metrics):
        with pytest.raises(AttributeErrorNoSplit):
            Evaluate(cv_strategy=None, metrics=metrics)

    def test_evaluate_with_invalid_metrics(self, cv_strategy):
        with pytest.raises(TypeError):
            Evaluate(cv_strategy=cv_strategy, metrics=None)

    def test_evaluate_with_invalid_metric_arguments(self, cv_strategy):
        metrics = {"custom_metric": lambda x: x}
        with pytest.raises(ValueError):
            Evaluate(cv_strategy=cv_strategy, metrics=metrics)

    def test_evaluate_with_invalid_metric_annotations(self, cv_strategy):
        def _custom_metric(x: dict, y: dict) -> dict:
            return x + y

        metrics = {"custom_metric": _custom_metric}
        with pytest.raises(TypeError):
            Evaluate(cv_strategy=cv_strategy, metrics=metrics)

    def test__validate_metrics_with_valid_metrics(self):
        metrics = {
            "accuracy": accuracy_score,
            "precision": precision_score,
            "recall": recall_score,
        }
        Evaluate._validate_metrics(metrics)

    def test__validate_metrics_with_invalid_metrics_type(self):
        metrics = "accuracy_score"
        with pytest.raises(TypeError):
            Evaluate._validate_metrics(metrics)

    def test__validate_metrics_with_invalid_metric_key_type(self):
        metrics = {
            1: accuracy_score,
            "precision": precision_score,
            "recall": recall_score,
        }
        with pytest.raises(TypeError):
            Evaluate._validate_metrics(metrics)

    def test__validate_metrics_with_invalid_metric_value_type(self):
        metrics = {
            "accuracy": "accuracy_score",
            "precision": precision_score,
            "recall": recall_score,
        }
        with pytest.raises(TypeError):
            Evaluate._validate_metrics(metrics)

    def test__validate_metrics_with_invalid_metric_arguments(self):
        metrics = {"custom_metric": lambda x: x}
        with pytest.raises(ValueError):
            Evaluate._validate_metrics(metrics)

    def test__validate_metrics_with_invalid_metric_annotations(self):
        def _custom_metric(x: dict, y: dict) -> dict:
            return x + y

        metrics = {"custom_metric": _custom_metric}
        with pytest.raises(TypeError):
            Evaluate._validate_metrics(metrics)

    def test__validate_cv_strategy_with_valid_cv_strategy(self):
        cv_strategy = KFold()
        Evaluate._validate_cv_strategy(cv_strategy)

    def test__validate_cv_strategy_str(self):
        cv_strategy = "invalid_cv_strategy"
        with pytest.raises(AttributeErrorNoSplit):
            Evaluate._validate_cv_strategy(cv_strategy)

    def test__validate_cv_strategy_callable(self):
        def invalid_cv_strategy(x):
            return x

        with pytest.raises(AttributeErrorNoSplit):
            Evaluate._validate_cv_strategy(invalid_cv_strategy)

    def test__validate_cv_strategy_with_cv_strategy_missing_split_method(self):
        class InvalidCVStrategy:
            pass

        cv_strategy = InvalidCVStrategy()
        with pytest.raises(AttributeErrorNoSplit):
            Evaluate._validate_cv_strategy(cv_strategy)

    def test__validate_cv_strategy_with_cv_strategy_split_method_not_callable(self):
        class InvalidCVStrategy:
            split = "invallid_split"

        cv_strategy = InvalidCVStrategy()
        with pytest.raises(AttributeErrorNoSplit):
            Evaluate._validate_cv_strategy(cv_strategy)
