import numpy as np
from sklearn.linear_model import LogisticRegression
from model_chassis.model_step.modelstep import EstimatorStep


# Test case for fitting the estimator
def test_estimator_step_fit():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    estimator = LogisticRegression
    step = EstimatorStep("estimator", estimator)
    step.fit(X, y)
    assert step._is_fitted is True


# Test case for making predictions
def test_estimator_step_predict():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    estimator = LogisticRegression
    step = EstimatorStep("estimator", estimator)
    step.fit(X, y)
    predictions = step.predict(X)
    assert len(predictions) == len(y)


# Test case for computing class probabilities
def test_estimator_step_predict_proba():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    estimator = LogisticRegression
    step = EstimatorStep("estimator", estimator)
    step.fit(X, y)
    probabilities = step.predict_proba(X)
    assert len(probabilities) == len(y)


# Test case for checking if the estimator is fitted
def test_estimator_step_check_is_fitted():
    estimator = LogisticRegression
    step = EstimatorStep("estimator", estimator)
    assert step._check_is_fitted() is False
