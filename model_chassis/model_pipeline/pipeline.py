import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Union, List, Any
from model_chassis.model_step.modelstep import ModelStep, TransformerStep, EstimatorStep


class ModelPipeline(ABC):
    """
    A base class for defining a model pipeline.

    Parameters:
        steps: A dictionary containing the steps of the pipeline. Each step can be either a `ModelStep` or another `ModelPipeline`.

    Attributes:
        steps: A dictionary containing the steps of the pipeline.

    Methods:
        stepnames: Returns a list of the names of the steps in the pipeline.
        fit: Fits the pipeline to the training data.
        predict: Predicts the target variable using the fitted pipeline.
        transform: Transforms the input data using the fitted pipeline.
    """

    def __init__(self, steps: Union[Dict[str, ModelStep], Dict[str, "ModelPipeline"]]):
        self.steps = steps

    @property
    def stepnames(self):
        """
        Returns a list of the names of the steps in the pipeline.

        Returns:
        - A list of strings representing the names of the steps in the pipeline.
        """
        return list(self.named_steps.keys())

    @abstractmethod
    def fit(self, X: np.array, y: List):
        """
        Fits the pipeline to the training data.
        """
        pass

    @abstractmethod
    def fit_tranform(self, X: np.array, y: List):
        """
        Fits the pipeline to the given input data X and target variable y, then transforms the input data X.
        """
        pass

    @abstractmethod
    def transform(self, X: np.array):
        """
        Transforms the input data X using the fitted pipeline.
        """
        pass

    def check_last_step(self):
        """
        Check if the last step in the pipeline is a transformer.

        Returns:
        - True if the last step is a transformer, False otherwise.

        """
        last_step = list(self.steps.values())[-1]
        if isinstance(last_step, ModelPipeline):
            return last_step.check_last_step()
        else:
            return type(last_step)

    def validate_last_step(self, _type: Any) -> bool:
        """
        Check if the last step in the pipeline is a transformer.

        Returns:
            True if the last step is a transformer, False otherwise.

        """
        _step_type = self.check_last_step()
        if _step_type == _type:
            return True
        else:
            return False


class EstimatorPipeline(ModelPipeline):
    """
    A pipeline class for estimating models.

    Parameters:
        steps: A dictionary containing the steps of the pipeline. Each step is represented by a key-value pair,
             where the key is the name of the step and the value is either a ModelStep or another ModelPipeline.

    Attributes:
        estimators: A list of estimators used in the pipeline.

    Methods:
        fit(X, y): Fits the pipeline to the given input data X and target variable y.
        predict(X): Makes predictions using the fitted pipeline on the input data X.
        transform(X): Transforms the input data X using the fitted pipeline.
        get_estimator(steps): Returns the last estimator in the pipeline.
    """

    def __init__(self, steps: Union[Dict[str, ModelStep], Dict[str, "ModelPipeline"]]):
        super().__init__(steps)
        self.estimators = self.get_estimator(steps)
        assert self.validate_last_step(
            _type=EstimatorStep
        ), "The last step in the pipeline must be a Estimator."

    def fit(self, X: np.array, y: List) -> "EstimatorPipeline":
        """
        Fits the pipeline to the given input data X and target variable y.

        Parameters:
            X: The input data.
            y: The target variable.

        Returns:
            self: The fitted pipeline.

        """
        for _, step in self.steps.items():
            step.fit(X, y)
        return self

    def predict(self, X: np.array) -> np.array:
        """
        Makes predictions using the fitted pipeline on the input data X.

        Parameters:
            X: The input data.

        Returns:
            X: The predicted values.

        """
        # Everything is an transformer except the last step
        for _, step in list(self.steps.items())[:-1]:
            X = step.transform(X)
        X = list(self.steps.values())[-1].predict(X)
        return X

    def transform(self, X: np.array) -> np.array:
        """
        Transforms the input data X using the fitted pipeline.

        Parameters:
            X: The input data.

        Returns:
            X: The transformed data.

        """
        # Everything is an transformer except the last step, so we can transform all the steps except the last one
        for _, step in list(self.steps.items())[:-1]:
            X = step.transform(X)
        return X

    def fit_tranform(self, X: np.array, y: List) -> np.array:
        """
        Fits the pipeline to the given input data X and target variable y, then transforms the input data X.

        Parameters:
            X: The input data.
            y: The target variable.

        Returns:
            X: The transformed data.

        """
        self.fit(X, y)
        return self.transform(X)

    def fit_predict(self, X: np.array, y: List) -> np.array:
        """
        Fits the pipeline to the given input data X and target variable y, then makes predictions using the fitted pipeline.

        Parameters:
            X: The input data.
            y: The target variable.

        Returns:
            X: The predicted values.

        """
        self.fit(X, y)
        return self.predict(X)

    def get_estimator(
        self, steps: Union[Dict[str, ModelStep], Dict[str, "ModelPipeline"]]
    ) -> ModelStep:
        """
        Returns the last estimator in the pipeline.

        Parameters:
            steps: The steps of the pipeline.

        Returns:
            last_step: The last estimator in the pipeline.

        """
        last_step = list(steps.values())[-1]
        if isinstance(last_step, ModelPipeline):
            last_step = self.get_estimator(last_step)
        return last_step


class TransformerPipeline(ModelPipeline):
    """
    A pipeline for transforming data using a series of steps.

    Parameters:
        steps: A dictionary containing the steps of the pipeline. Each step can be either a ModelStep or another ModelPipeline.

    Methods:
        fit(X, y): Fit the pipeline to the training data.
        predict(X): Make predictions using the pipeline.
        transform(X): Transform the data using the pipeline.
    """

    def __init__(self, steps: Union[Dict[str, ModelStep], Dict[str, "ModelPipeline"]]):
        super().__init__(steps)
        assert self.validate_last_step(
            _type=TransformerStep
        ), "The last step in the pipeline must be a transformer."

    def fit(self, X: np.array, y: List) -> "TransformerPipeline":
        """
        Fit the pipeline to the training data.

        Parameters:
             X: The input features.
             y: The target variable.

        Returns:
            self: The fitted pipeline.
        """
        for _, step in self.steps.items():
            step.fit(X, y)
        return self

    def fit_tranform(self, X: np.array, y: List) -> np.array:
        """
        Fits the model to the training data and transforms the input data.

        Parameters:
            X (array-like): The input data to be transformed.
            y (array-like): The target variable.

        Returns:
            array-like: The transformed input data.

        """
        self.fit(X, y)
        return self.transform(X)

    def predict(self, X: np.array) -> np.array:
        """
        Make predictions using the pipeline.

        Parameters:
            X: The input features.

        Returns:
            X: The predicted values.
        """
        for _, step in self.steps.items():
            X = step.predict(X)
        return X

    def transform(self, X: np.array) -> np.array:
        """
        Transform the data using the pipeline.

        Parameters:
            X: The input features.

        Returns:
            X: The transformed data.
        """
        for _, step in self.steps.items():
            X = step.transform(X)
        return X
