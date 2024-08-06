import pickle as pkl
from abc import ABC, abstractmethod
from typing import Any, Self

import pandas as pd
from numpy import ndarray

from model_chassis.model_step.modelstep import EstimatorStep, ModelStep, TransformerStep


class ReconstructorBase(ABC):
    @abstractmethod
    def reconstruct(self, X, cols):
        pass


class PandasReconstructor(ReconstructorBase):
    def __init__(self, X, cols):
        self.X = X
        self.cols = cols

    def __call__(self):
        return self.reconstruct(self.X, self.cols)

    def reconstruct(self, X, cols):
        return pd.DataFrame(X, columns=cols)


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
    def fit(self, X: ndarray, y: list):
        """
        Fits the pipeline to the training data.
        """
        pass

    @abstractmethod
    def fit_transform(self, X: ndarray, y: list):
        """
        Fits the pipeline to the given input data X and target variable y, then transforms the input data X.
        """
        pass

    @abstractmethod
    def transform(self, X: ndarray):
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


class PipeMixin:
    def check_last_step(self):
        """
        Check if the last step in the pipeline is a transformer.

        Returns:
        - True if the last step is a transformer, False otherwise.

        """
        last_step = list(self.steps.values())[-1]
        if isinstance(last_step, ModelPipelineBase):
            return last_step.check_last_step()
        else:
            return type(last_step)

    def return_last_step(self):
        last_step = list(self.steps.values())[-1]
        if isinstance(last_step, ModelPipelineBase):
            return last_step.check_last_step()
        else:
            return last_step

    def validate_last_step(self, check_type: Any) -> bool:
        """
        Check if the last step in the pipeline is a transformer.

        Returns:
            True if the last step is a transformer, False otherwise.
        """
        _step_type = self.check_last_step()
        return _step_type == check_type

    # Find the maximum length of the keys for formatting
    def _get_max_str_lengths(self, pipeline_steps_dict: dict, parent_key: str = ""):
        """
        Recursively calculates the maximum lengths of the keys and values in a dictionary.

        Args:
            pipeline_steps_dict (dict): The dictionary to calculate the maximum lengths for.
            parent_key (str, optional): The parent key to prepend to the current key. Defaults to "".

        Returns:
            tuple: A tuple containing the maximum key length and the maximum value length.
        """
        max_key_length = 0
        max_val_length = 0
        for k, v in pipeline_steps_dict.items():
            new_key = f"{parent_key}.{k}" if parent_key else k
            if isinstance(v, ModelPipelineBase):
                key_len, val_len = self._get_max_str_lengths(v.steps, new_key)
            else:
                key_len = len(new_key)
                val_len = len(str(v))
            max_key_length = max(max_key_length, key_len)
            max_val_length = max(max_val_length, val_len)
        return max_key_length, max_val_length

    def __str__(self):
        """
        Returns a string representation of the ModelPipelineBase object.

        The string representation includes a table with the keys and values of the nested steps in the ModelPipelineBase object.

        Returns:
            str: A string representation of the ModelPipelineBase object.
        """

        # Append each key-value pair
        def append_nested(d, parent_key=""):
            nonlocal table_str
            for k, v in d.items():
                new_key = f"{parent_key}.{k}" if parent_key else k
                if isinstance(v, ModelPipelineBase):
                    append_nested(v.steps, new_key)
                else:
                    table_str += f"{new_key.ljust(max_key_length)} | {str(v).ljust(max_val_length)}\n"

        parent_key = ""
        max_key_length, max_val_length = self._get_max_str_lengths(
            self.steps, parent_key
        )

        # Create the header
        table_str = f"{'Key'.ljust(max_key_length)} | {'Value'.ljust(max_val_length)}\n"
        table_str += "-" * (max_key_length + max_val_length + 3) + "\n"

        append_nested(self.steps, parent_key)
        return table_str

    def store_model_as_pickle(self, filename: str) -> None:
        """
        Store the model pipeline as a pickle file.

        Args:
            filename (str): The filename to save the model pipeline to.
        """
        file_type = ".pkl"
        with open(f"{filename}{file_type}", "wb") as f:
            pkl.dump(self, f)


class TransformerPipeline(PipeMixin, ModelPipelineBase):
    """
    A pipeline for transforming data using a series of steps.

    Parameters:
        steps: A dictionary containing the steps of the pipeline. Each step can be either a ModelStep or another ModelPipeline.

    Methods:
        fit(X, y): Fit the pipeline to the training data.
        predict(X): Make predictions using the pipeline.
        transform(X): Transform the data using the pipeline.
    """

    def __init__(self, steps: dict[str, ModelPipelineBase] | dict[str, ModelStep]):
        self.steps = steps
        self.reconstructor = PandasReconstructor
        assert self.validate_last_step(
            check_type=TransformerStep
        ), "The last step in the pipeline must be a transformer."

    def fit(self, X: ndarray, y: list) -> Self:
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
            X = step.transform(X)
        return self

    def fit_transform(self, X: ndarray, y: list) -> ndarray:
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

    def transform(self, X: ndarray) -> ndarray:
        """
        Transform the data using the pipeline.

        Parameters:
            X: The input features.

        Returns:
            X: The transformed data.
        """

        for _, step in self.steps.items():
            if hasattr(X, "columns"):
                cols = X.columns
            else:
                cols = None
            if hasattr(step, "transform"):
                _X = step.transform(X)
            if cols is not None:
                X[cols] = self.reconstructor(_X, cols)()
        return X

    def store_model_as_pickle(self, filename: str):
        PipeMixin.store_model_as_pickle(self, filename)


class EstimatorPipeline(ModelPipelineBase, PipeMixin):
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

    def __init__(self, steps: dict[str, ModelPipelineBase] | dict[str, ModelStep]):
        self.steps = steps
        self.reconstructor = PandasReconstructor
        assert self.validate_last_step(
            check_type=EstimatorStep
        ), "The last step in the pipeline must be a Estimator."
        self.estimator = self.return_last_step()

    def predict_proba(self, X: ndarray) -> ndarray:
        """
        Makes predictions using the fitted pipeline on the input data X.

        Parameters:
            X: The input data.

        Returns:
            X: The predicted values.

        """
        # Everything is an transformer except the last step
        for _, step in list(self.steps.items())[:-1]:
            assert isinstance(
                step, TransformerStep | ModelPipelineBase | EstimatorStep
            ), "The step must be a ModelStep or ModelPipeline."
            if hasattr(X, "columns"):
                cols = X.columns
            else:
                cols = None
            if hasattr(step, "transform"):
                X = step.transform(X)
                if cols:
                    X = self.reconstructor(X, cols)()
            else:
                X = pd.DataFrame(step.predict(X))

        X = self.estimator.predict_proba(X)
        return X

    def fit(self, X: ndarray, y: list) -> Self:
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
            if not isinstance(step, EstimatorStep):
                if hasattr(X, "columns"):
                    cols = X.columns
                else:
                    cols = None
                if hasattr(step, "transform"):
                    _X = step.transform(X)
                    if cols is not None:
                        X = self.reconstructor(_X, cols)()
                    else:
                        X = _X
        return self

    def predict(self, X: ndarray) -> ndarray:
        """
        Makes predictions using the fitted pipeline on the input data X.

        Parameters:
            X: The input data.

        Returns:
            X: The predicted values.

        """
        # Everything is an transformer except the last step
        for _, step in list(self.steps.items())[:-1]:
            assert isinstance(
                step, TransformerStep | ModelPipelineBase | EstimatorStep
            ), "The step must be a ModelStep or ModelPipeline."
            if hasattr(step, "transform"):
                X = step.transform(X)
            else:
                X = pd.DataFrame(step.predict(X))

        X = self.estimator.predict(X)
        return X

    def transform(self, X: ndarray) -> ndarray:
        """
        Transforms the input data X using the fitted pipeline.

        Parameters:
            X: The input data.

        Returns:
            X: The transformed data.

        """
        # Everything is an transformer except the last step, so we can transform all the steps except the last one
        for _, step in list(self.steps.items())[:-1]:
            if hasattr(step, "transform"):
                X = step.transform(X)
        return X

    def fit_transform(self, X: ndarray, y: list) -> ndarray:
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

    def store_model_as_pickle(self, filename: str):
        PipeMixin.store_model_as_pickle(self, filename)
