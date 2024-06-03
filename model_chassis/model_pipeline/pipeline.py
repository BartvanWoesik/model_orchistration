from abc import ABC, abstractmethod
from typing import Dict, Union
from model_chassis.model_step.modelstep import ModelStep



class ModelPipeline(ABC):
    """
    A base class for defining a model pipeline.

    Parameters:
    - steps: A dictionary containing the steps of the pipeline. Each step can be either a `ModelStep` or another `ModelPipeline`.

    Attributes:
    - steps: A dictionary containing the steps of the pipeline.

    Methods:
    - stepnames: Returns a list of the names of the steps in the pipeline.
    - fit: Fits the pipeline to the training data.
    - predict: Predicts the target variable using the fitted pipeline.
    - transform: Transforms the input data using the fitted pipeline.
    """

    def __init__(self, steps: Union[Dict[str, ModelStep], Dict[str, 'ModelPipeline']]):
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
    def fit(self, X, y):
        """
        Fits the pipeline to the training data.

        Parameters:
        - X: The input features.
        - y: The target variable.
        """
        pass
 


class EstimatorPipeline(ModelPipeline):
    """
    A pipeline class for estimating models.

    Parameters:
    - steps: A dictionary containing the steps of the pipeline. Each step is represented by a key-value pair,
             where the key is the name of the step and the value is either a ModelStep or another ModelPipeline.

    Attributes:
    - estimators: A list of estimators used in the pipeline.

    Methods:
    - fit(X, y): Fits the pipeline to the given input data X and target variable y.
    - predict(X): Makes predictions using the fitted pipeline on the input data X.
    - transform(X): Transforms the input data X using the fitted pipeline.
    - get_estimator(steps): Returns the last estimator in the pipeline.

    """

    def __init__(self, steps: Union[Dict[str, ModelStep], Dict[str, 'ModelPipeline']]):
        super().__init__(steps)
        self.estimators = self.get_estimator(steps)

    def fit(self, X, y):
        """
        Fits the pipeline to the given input data X and target variable y.

        Parameters:
        - X: The input data.
        - y: The target variable.

        Returns:
        - self: The fitted pipeline.

        """
        for _, step in self.steps.items():
            step.fit(X, y)
        return self

    def predict(self, X):
        """
        Makes predictions using the fitted pipeline on the input data X.

        Parameters:
        - X: The input data.

        Returns:
        - X: The predicted values.

        """
        for _, step in self.steps.items():
            X = step.predict(X)
        return X

    def transform(self, X):
        """
        Transforms the input data X using the fitted pipeline.

        Parameters:
        - X: The input data.

        Returns:
        - X: The transformed data.

        """
        for _, step in self.steps.items():
            X = step.transform(X)
        return X

    def get_estimator(self, steps):
        """
        Returns the last estimator in the pipeline.

        Parameters:
        - steps: The steps of the pipeline.

        Returns:
        - last_step: The last estimator in the pipeline.

        """
        last_step = steps.last().values()
        if isinstance(last_step, ModelPipeline):
            last_step = self.get_estimator(last_step)
        return last_step
    

class TransformerPipeline(ModelPipeline):
    """
    A pipeline for transforming data using a series of steps.

    Parameters:
    - steps: A dictionary containing the steps of the pipeline. Each step can be either a ModelStep or another ModelPipeline.

    Methods:
    - fit(X, y): Fit the pipeline to the training data.
    - predict(X): Make predictions using the pipeline.
    - transform(X): Transform the data using the pipeline.
    """

    def __init__(self, steps: Union[Dict[str, ModelStep], Dict[str, 'ModelPipeline']]):
        super().__init__(steps)

    def fit(self, X, y):
        """
        Fit the pipeline to the training data.

        Parameters:
        - X: The input features.
        - y: The target variable.

        Returns:
        - self: The fitted pipeline.
        """
        for _, step in self.steps.items():
            step.fit(X, y)
        return self

    def predict(self, X):
        """
        Make predictions using the pipeline.

        Parameters:
        - X: The input features.

        Returns:
        - X: The predicted values.
        """
        for _, step in self.steps.items():
            X = step.predict(X)
        return X

    def transform(self, X):
        """
        Transform the data using the pipeline.

        Parameters:
        - X: The input features.

        Returns:
        - X: The transformed data.
        """
        for _, step in self.steps.items():
            X = step.transform(X)
        return X



    