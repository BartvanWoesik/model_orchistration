import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from model_chassis.model_step.modelstep import EstimatorStep


@pytest.fixture
def train_data():
    multiplier = 100
    X = np.array([[1, 2], [3, 4]] * multiplier)
    X = pd.DataFrame(X)
    y = [0, 1] * multiplier
    return X, np.array(y)


@pytest.fixture
def get_estimator_step():
    estimator = LogisticRegression
    step = EstimatorStep("estimator", estimator)
    return step


@pytest.fixture
def pipeline_mold_config():
    with open("tests/pipelinemoldtest.yaml", "r") as file:
        config = yaml.safe_load(file)
    return config["model_steps"]
