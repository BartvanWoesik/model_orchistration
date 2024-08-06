import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold

from model_chassis.model_evaluate.evaluate import Evaluate
from model_chassis.model_pipeline.paramcollect import ParamCollector
from model_chassis.model_pipeline.pipelinemold import PipelineMold
from model_chassis.model_tuning.optuna_objective import OptunaTuning
from model_chassis.modelorch import ModelMetaData, ModelOrchestrator


@pytest.fixture
def model_orchestrator(pipeline_mold_config):
    collector = ParamCollector()
    run_name = "test_run"
    tune_strategy = OptunaTuning
    evaluator = Evaluate(KFold(), {"accuracy": accuracy_score})
    return ModelOrchestrator(
        pipeline_mold_config,
        collector,
        run_name,
        tune_strategy,
        PipelineMold,
        evaluator,
    )


class TestModelOrchestrator:
    def test_create_meta_data_object(self, model_orchestrator):
        model_orchestrator.create_meta_data()
        assert isinstance(model_orchestrator.metadata, ModelMetaData)

    def test_create_meta_data_content(self, model_orchestrator):
        model_orchestrator.create_meta_data()
        assert "run_name" in model_orchestrator.metadata
        assert "pipeline_steps" in model_orchestrator.metadata
        assert "hyperparameters" in model_orchestrator.metadata

    def test_fit_with_default_params(self, model_orchestrator):
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        metrics = model_orchestrator.fit_with_default_params(pd.DataFrame(X), y)
        assert isinstance(metrics, dict)
        assert "accuracy" in metrics
        assert isinstance(metrics["accuracy"], float)

    def test_fit_with_best_params(self, model_orchestrator):
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        with pytest.raises(ValueError):
            model_orchestrator.fit_with_best_params(pd.DataFrame(X), y)

        model_orchestrator.tune(X, y, n_trials=10)
        metrics = model_orchestrator.fit_with_best_params(pd.DataFrame(X), y)
        assert isinstance(metrics, dict)
        assert "accuracy" in metrics
        assert isinstance(metrics["accuracy"], float)

    def test_store_model_meta_data(self, model_orchestrator):
        model_orchestrator.create_meta_data()
        model_orchestrator.store_model_meta_data()
        # Assert that the metadata file exists

    def test_store_model_pipeline(self, model_orchestrator):
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        model_orchestrator.fit_with_default_params(pd.DataFrame(X), y)
        model_orchestrator.store_model_pipeline()
        # Assert that the pipeline file exists

    def test_tune(self, model_orchestrator):
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        model_orchestrator.tune(X, y, n_trials=10)
        assert model_orchestrator._is_tuned
        assert isinstance(model_orchestrator._best_params, dict)

    def test_best_params(self, model_orchestrator):
        with pytest.raises(ValueError):
            model_orchestrator.best_params

        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        model_orchestrator.tune(X, y, n_trials=10)
        best_params = model_orchestrator.best_params
        assert isinstance(best_params, dict)
