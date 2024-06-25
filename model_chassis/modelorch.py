# This modelorchestrator should have the functionality of a facade. In a train script this should be the only thing you need to traint the model
# This is import to have a clean train / tune script
# For understanding the problem and finetuning the model, the user should be able to look at the different parts of the model, but for training the model
import json
import pickle
from copy import deepcopy
from typing import Any

from sklearn.metrics import accuracy_score

from model_chassis.model_pipeline.paramcollect import ParamCollectorBase
from model_chassis.model_pipeline.pipeline import ModelPipelineBase
from model_chassis.model_pipeline.pipelinemold import PipelineMold
from model_chassis.utils import get_git_commit_message


class ModelOrchestrator:
    """
    Class representing the model orchestrator.

    Args:
        cfg (dict[str, Any]): Configuration dictionary.
        collector (ParamCollectorBase): Parameter collector object.
        run_name (str): Name of the run.

    Attributes:
        metadata (dict): Metadata dictionary.
        collector (ParamCollectorBase): Parameter collector object.
        cfg (dict[str, Any]): Configuration dictionary.
        pipemold (PipelineMold): Pipeline mold object.
        pipeline (Pipeline): Pipeline object.

    """

    def __init__(
        self,
        cfg: dict[str, Any],
        collector: ParamCollectorBase,
        run_name: str,
        tune_strategy: callable,
    ) -> None:
        self.metadata: dict = {}
        self.run_name: str = run_name
        self.collector: ParamCollectorBase = collector
        self.cfg: dict = cfg
        self.pipemold: PipelineMold = PipelineMold(deepcopy(cfg), self.collector)
        self.pipeline: ModelPipelineBase = self.pipemold.get_pipeline()
        self.tune_strategy = tune_strategy("maximize", self.pipemold, accuracy_score)

    def create_meta_data(self):
        """
        Create metadata for the model.

        This method sets the hyperparameters and pipeline steps in the metadata dictionary.

        """
        self.metadata = ModelMetaData(
            self.run_name,
            self.pipeline.stepnames,
            self.pipemold.hyperparameters,
        )

    def __str__(self):
        match self.metadata:
            case {}:
                self.create_meta_data()

        seperator = "\t|\t"

        # Start with a header
        table_str = "Attribute" + seperator + "Value\n" + "-" * 70 + "\n"

        # Iterate over items and add them to the string
        for key, value in self.metadata.items():
            table_str += f"{key}{seperator}{value}\n"

        return table_str

    def construct_full_param_space(self):
        """
        Construct the full parameter space.

        Returns:
            dict: The full parameter space.

        """
        return self.collector.get_hyperparameter_space(self.cfg)

    def store_model_meta_data(self):
        """
        Store the model metadata.

        This method saves the metadata dictionary to a JSON file.

        """
        self.metadata.store()

    def store_model_pipeline(self):
        """
        Store the model pipeline.

        This method saves the pipeline object to a pickle file.

        """
        with open("pipeline.pkl", "wb") as f:
            pickle.dump(self.pipeline, f)

    def tune(self, X, y, n_trials=1000):
        self.tune_strategy.tune(X, y, n_trials)


class ModelMetaData(dict):
    def __init__(self, run_name: str, step_names: str, hyperparameters: dict):
        self["run_name"] = run_name
        self["commit_message"] = get_git_commit_message()
        self["pipeline_steps"] = step_names
        self["hyperparameters"] = hyperparameters

    def store(self):
        with open("metadata.json", "w") as f:
            json.dump(self, f, indent=4)
