from abc import ABC, abstractmethod

from model_chassis.data_utils.datasetbase import df
from model_chassis.model_step.modelstep import ModelStep


class ReconstructorBase(ABC):
    @abstractmethod
    def reconstruct(self, X, cols):
        pass


class ModelPipelineBase(ABC):
    """
    A base class for defining a model pipeline.

    Parameters:
        steps: A dictionary containing the steps of the pipeline. Each step can be either a `ModelStep` or another `ModelPipeline`.

    Attributes:
        steps: A dictionary containing the steps of the pipeline.

    Methods:
        fit: Fits the pipeline to the training data.
        predict: Predicts the target variable using the fitted pipeline.
        transform: Transforms the input data using the fitted pipeline.
    """

    steps: dict[str, "ModelPipelineBase"] | dict[str, ModelStep]

    @property
    def stepnames(self):
        """
        Returns a list of the names of the steps in the pipeline.

        Returns:
        - A list of strings representing the names of the steps in the pipeline.
        """
        return list(self.steps.keys())

    @abstractmethod
    def fit(self, X: df, y: list):
        """
        Fits the pipeline to the training data.
        """
        pass

    @abstractmethod
    def fit_transform(self, X: df, y: list):
        """
        Fits the pipeline to the given input data X and target variable y, then transforms the input data X.
        """
        pass

    @abstractmethod
    def transform(self, X: df):
        """
        Transforms the input data X using the fitted pipeline.
        """
        pass

    @abstractmethod
    def store_model_as_pickle(self, filename: str) -> None:
        """
        Store the model pipeline as a pickle file.

        Args:
            filename (str): The filename to save the model pipeline to.
        """
        pass
