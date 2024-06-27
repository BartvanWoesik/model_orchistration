from copy import deepcopy

import pytest
import yaml

from model_chassis.model_pipeline.paramcollect import ParamCollector
from model_chassis.model_pipeline.pipeline import ModelPipelineBase
from model_chassis.model_pipeline.pipelinemold import PipelineMold


@pytest.fixture
def param_collect():
    return ParamCollector()


@pytest.fixture
def pipeline_mold_config():
    with open("tests/pipelinemoldtest.yaml", "r") as file:
        config = yaml.safe_load(file)
    return config["model_steps"]


@pytest.fixture
def pipeline_mold(pipeline_mold_config, param_collect):
    return PipelineMold(deepcopy(pipeline_mold_config), collector=param_collect)


class TestPipelineMold:
    def test_get_pipeline(self, pipeline_mold):
        pipeline = pipeline_mold.get_pipeline()
        assert isinstance(pipeline, ModelPipelineBase)

    def test_find_hyperparameters(self, pipeline_mold_config, param_collect):
        hyperparameters = param_collect.get_hyperparameter_space(
            deepcopy(pipeline_mold_config)
        )
        assert hyperparameters == {
            "steps__scaler_pipeline__steps__scaler__hyperparameters": {
                "with_mean": {"trial_type": "bool", "default_value": True}
            },
            "steps__scaler2__hyperparameters": {
                "with_mean": {"trial_type": "bool", "default_value": True}
            },
            "steps__RFClass__hyperparameters": {
                "n_estimators": {
                    "trial_type": "int_",
                    "search_space": [10, 100],
                    "default_value": 10,
                },
                "max_depth": {
                    "trial_type": "int_",
                    "search_space": [10, 100],
                    "default_value": 10,
                },
            },
        }

    def test_find_default_hyperparameters(self, param_collect, pipeline_mold_config):
        default_hyperparameters = param_collect.get_default_hyperparameters(
            deepcopy(pipeline_mold_config)
        )

        assert default_hyperparameters == {
            "steps__scaler_pipeline__steps__scaler__hyperparameters": {
                "with_mean": True
            },
            "steps__scaler2__hyperparameters": {"with_mean": True},
            "steps__RFClass__hyperparameters": {"n_estimators": 10, "max_depth": 10},
        }
