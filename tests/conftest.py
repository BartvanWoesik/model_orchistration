import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from model_chassis.model_step.modelstep import EstimatorStep


@pytest.fixture
def train_data():
    X = np.array([[1, 2], [3, 4]])
    y = [0, 1]
    return X, y


@pytest.fixture
def get_estimator_step():
    estimator = LogisticRegression
    step = EstimatorStep("estimator", estimator)
    return step
