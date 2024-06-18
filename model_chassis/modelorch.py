# This modelorchestrator should have the functionality of a facade. In a train script this should be the only thing you need to traint the model
# This is import to have a clean train / tune script
# For understanding the problem and finetuning the model, the user should be able to look at the different parts of the model, but for training the model
import json
import pickle
from copy import deepcopy
from typing import Any

from model_chassis.model_pipeline.paramcollect import ParamCollectorBase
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
        self, cfg: dict[str, Any], collector: ParamCollectorBase, run_name: str
    ) -> None:
        self.metadata = {}
        self.metadata["run_name"] = run_name
        self.collector = collector
        self.cfg = cfg
        self.pipemold = PipelineMold(deepcopy(cfg), self.collector)
        self.pipeline = self.pipemold.get_pipeline()

    def create_meta_data(self):
        """
        Create metadata for the model.

        This method sets the hyperparameters and pipeline steps in the metadata dictionary.

        """
        # Meta data shoudl be limited to the most importent information.
        # There this could be a seperate class and move this business logic to that class
        self.metadata["hyperparameters"] = self.pipemold.hyperparameters
        self.metadata["commit_message"] = get_git_commit_message()
        self.metadata["pipeline_steps"] = self.pipeline.stepnames

    def construct_full_param_space(self):
        """
        Construct the full parameter space.

        Returns:
            dict: The full parameter space.

        """
        return self.collector.get_hyperparameter_space(self.cfg)

    # MetaData en Pipeline should be able to handle storage
    def store_model_meta_data(self):
        """
        Store the model metadata.

        This method saves the metadata dictionary to a JSON file.

        """
        with open("metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=4)

    def store_model_pipeline(self):
        """
        Store the model pipeline.

        This method saves the pipeline object to a pickle file.

        """
        with open("pipeline.pkl", "wb") as f:
            pickle.dump(self.pipeline, f)
