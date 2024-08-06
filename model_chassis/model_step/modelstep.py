from abc import ABC, abstractmethod
from typing import Any, List, Optional, Self

from numpy import ndarray


class NotFittedError(Exception):
    """Exception raised when an Step is not fitted."""

    def __init__(self, step_name: str):
        message: str = "Step is not fitted."
        self.step_name = step_name
        self.message = f"{message} Step: {step_name}"
        super().__init__(self.message)


class BaseModelStep(ABC):
    @abstractmethod
    def fit(self, X: ndarray, y: list) -> Self:
        pass


class ModelStepMixin:
    modelcomponent: Any
    _is_fitted: bool

    def __str__(self) -> str:
        return self.modelcomponent.__class__.__name__

    def _check_is_fitted(self) -> bool:
        """
        Checks if the estimator is fitted.

        Returns:
            is_fitted (bool): Indicates whether the estimator is fitted.
        """
        return self._is_fitted


class ModelStep(BaseModelStep, ModelStepMixin):
    """
    Abstract base class for model steps.

    Attributes:
        name (str): The name of the model step.
    """

    def __init__(
        self,
        name: str,
        modelcomponent: Any,
        hyperparameters: dict[str, Any] | None = None,
        columns: Optional[List[int]] = None,
    ):
        """
        Initializes a new instance of the ModelStep class.

        Args:
            name (str): The name of the model step.
            hyperparameters (Dict, optional): The hyperparameters for the model step. Defaults to None.
            columns (List[int], optional): The columns to apply the transformation to. Defaults to None.
        """
        self.name: str = name
        self._is_fitted: bool = False
        if hyperparameters is None:
            hyperparameters = {}

        self.hyperparameters: dict = hyperparameters
        self.modelcomponent = modelcomponent(**self.hyperparameters)
        self.columns = columns

    def fit(self, X: ndarray, y: list) -> Self:
        """
        Fits the model step to the given input data.

        Args:
            X: The input features.
            y: The target variable.
        """
        if self.columns is not None:
            self.modelcomponent.fit(X[self.columns], y)
        else:
            self.modelcomponent.fit(X, y)
        self._is_fitted = True
        return self


class EstimatorStep(ModelStep):
    """
    A step in the model pipeline that represents an estimator.

    Parameters:
        name (str): The name of the estimator step.
        estimator: The estimator object.
        hyperparameters (Dict, optional): The hyperparameters for the estimator. Defaults to None.

    Attributes:
        estimator: The estimator object.
        _is_fitted (bool): Indicates whether the estimator has been fitted.

    Methods:
        fit(X, y): Fits the estimator to the training data.
        predict(X): Makes predictions using the fitted estimator.
        predict_proba(X): Computes class probabilities using the fitted estimator.
    """

    def predict(self, X: ndarray) -> ndarray:
        """
        Makes predictions using the fitted estimator.

        Parameters:
            X: The input features.

        Returns:
            predictions: The predicted values.
        """
        if not self._check_is_fitted():
            raise NotFittedError(self.name)
        if hasattr(self.modelcomponent, "predict"):
            return self.modelcomponent.predict(X)
        else:
            raise AttributeError("Estimator does not have 'predict' method.")

    def predict_proba(self, X: ndarray) -> ndarray:
        """
        Computes class probabilities using the fitted estimator.

        Parameters:
            X: The input features.

        Returns:
            probabilities: The class probabilities.
        """
        if not self._check_is_fitted():
            raise NotFittedError(self.name)
        if hasattr(self.modelcomponent, "predict_proba"):
            return self.modelcomponent.predict_proba(X)
        else:
            raise AttributeError("Estimator does not have 'predict_proba' method.")


class TransformerStep(ModelStep):
    """
    A step in the model pipeline that applies a transformer to the data.

    Parameters:
        name (str): The name of the step.
        transformer: The transformer object to be applied.
        hyperparameters (Dict, optional): The hyperparameters for the transformer. Defaults to None.
        columns (List[int], optional): The columns to apply the transformation to. Defaults to None.

    Attributes:
        transformer: The transformer object.
        _is_fitted (bool): Indicates whether the transformer has been fitted.

    Methods:
        fit(X, y): Fits the transformer to the data.
        transform(X): Applies the fitted transformer to the data.
        _check_is_fitted(): Checks if the transformer has been fitted.

    """

    def transform(self, X: ndarray) -> ndarray:
        """
        Applies the fitted transformer to the data.

        Parameters:
            X: The input data.

        Returns:
            transformed_data: The transformed data.

        Raises:
            AssertionError: If the transformer is not fitted.

        """
        if not self._check_is_fitted():
            raise NotFittedError(self.name)

        if self.columns is not None:
            X[list(self.columns)] = self.modelcomponent.transform(X[self.columns])
        else:
            cols = X.columns
            _X = self.modelcomponent.transform(X)
            X[cols] = _X
        return X
