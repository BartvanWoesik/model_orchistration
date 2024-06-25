import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from model_chassis.model_step.modelstep import EstimatorStep


@pytest.fixture
def train_data():
    multiplier = 100
    X = np.array([[1, 2], [3, 4]] * multiplier)
    y = [0, 1] * multiplier
    return np.array(X), np.array(y)


@pytest.fixture
def get_estimator_step():
    estimator = LogisticRegression
    step = EstimatorStep("estimator", estimator)
    return step
