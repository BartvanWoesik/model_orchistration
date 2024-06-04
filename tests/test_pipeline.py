import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from model_chassis.model_step.modelstep import EstimatorStep, TransformerStep
from model_chassis.model_pipeline.pipeline import EstimatorPipeline, TransformerPipeline


# Test case for EstimatorPipeline fit method
def test_estimator_pipeline_fit():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    steps = {"estimator": EstimatorStep("estimator", LogisticRegression)}
    pipeline = EstimatorPipeline(steps)
    pipeline.fit(X, y)
    assert pipeline.steps["estimator"]._is_fitted is True


# Test case for EstimatorPipeline predict method
def test_estimator_pipeline_predict():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    steps = {"estimator": EstimatorStep("estimator", LogisticRegression)}
    pipeline = EstimatorPipeline(steps)
    pipeline.fit(X, y)
    predictions = pipeline.predict(X)
    assert len(predictions) == len(y)


# Test case for EstimatorPipeline transform method
def test_estimator_pipeline_transform():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    steps = {"estimator": EstimatorStep("estimator", LogisticRegression)}
    pipeline = EstimatorPipeline(steps)
    pipeline.fit(X, y)
    transformed_data = pipeline.transform(X)
    assert transformed_data.shape == X.shape


# Test case for TransformerPipeline predict method
def test_transformer_pipeline_predict():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    steps = {"transformer": TransformerStep("transformer", StandardScaler)}
    pipeline = TransformerPipeline(steps)
    pipeline.fit(X, y)
    predictions = pipeline.transform(X)
    assert len(predictions) == len(y)


# Test case for TransformerPipeline transform method
def test_transformer_pipeline_transform():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    steps = {"transformer": TransformerStep("transformer", StandardScaler)}
    pipeline = TransformerPipeline(steps)
    pipeline.fit(X, y)
    transformed_data = pipeline.transform(X)
    assert transformed_data.shape == X.shape
