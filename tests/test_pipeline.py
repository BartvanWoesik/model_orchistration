import pytest
from sklearn.preprocessing import StandardScaler

from model_chassis.model_pipeline.pipeline import EstimatorPipeline, TransformerPipeline
from model_chassis.model_step.modelstep import TransformerStep


@pytest.mark.unit
class TestEstimatorPipeline:
    # Test case for EstimatorPipeline fit method
    def test_estimator_pipeline_fit(self, get_estimator_step, train_data):
        X, y = train_data
        steps = {"estimator": get_estimator_step}
        pipeline = EstimatorPipeline(steps)
        pipeline.fit(X, y)
        assert pipeline.steps["estimator"]._is_fitted is True

    # Test case for EstimatorPipeline predict method
    def test_estimator_pipeline_predict(self, get_estimator_step, train_data):
        X, y = train_data
        steps = {"estimator": get_estimator_step}
        pipeline = EstimatorPipeline(steps)
        pipeline.fit(X, y)
        predictions = pipeline.predict(X)
        assert len(predictions) == len(y)

    # Test case for EstimatorPipeline transform method
    def test_estimator_pipeline_transform(self, get_estimator_step, train_data):
        X, y = train_data
        steps = {"estimator": get_estimator_step}
        pipeline = EstimatorPipeline(steps)
        pipeline.fit(X, y)
        transformed_data = pipeline.transform(X)
        assert transformed_data.shape == X.shape


class TestTransformerPipeline:
    # Test case for TransformerPipeline predict method
    def test_transformer_pipeline_predict(self, train_data):
        X, y = train_data
        steps = {"transformer": TransformerStep("transformer", StandardScaler)}
        pipeline = TransformerPipeline(steps)
        pipeline.fit(X, y)
        predictions = pipeline.transform(X)
        assert len(predictions) == len(y)

    # Test case for TransformerPipeline transform method
    def test_transformer_pipeline_transform(self, train_data):
        X, y = train_data
        steps = {"transformer": TransformerStep("transformer", StandardScaler)}
        pipeline = TransformerPipeline(steps)
        pipeline.fit(X, y)
        transformed_data = pipeline.transform(X)
        assert transformed_data.shape == X.shape
