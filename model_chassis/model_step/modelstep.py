from typing import Dict, AnyStr, List, Any, Self
import numpy as np


class ModelStep:
    """
    Abstract base class for model steps.

    Attributes:
        name (str): The name of the model step.
    """

    def __init__(self, name: AnyStr, modelcomponent: Any, hyperparameters: Dict = None):
        """
        Initializes a new instance of the ModelStep class.

        Args:
            name (str): The name of the model step.
            hyperparameters (Dict, optional): The hyperparameters for the model step. Defaults to None.
        """
        self.name = name
        self._is_fitted = False
        if hyperparameters is None:
            self.hyperparameters = {}
        else:
            self.hyperparameters = hyperparameters
        self.modelcomponent = modelcomponent(**self.hyperparameters)

    def fit(self, X: np.array, y: List) -> Self:
        """
        Fits the model step to the given input data.

        Args:
            X: The input features.
            y: The target variable.
        """
        self.modelcomponent.fit(X, y)
        self._is_fitted = True
        return self

    def __str__(self) -> str:
        return self.modelcomponent.__class__.__name__

    def _check_is_fitted(self) -> bool:
        """
        Checks if the estimator is fitted.

        Returns:
            is_fitted (bool): Indicates whether the estimator is fitted.
        """
        return self._is_fitted

    def __new__(cls, *args, **kwargs):
        if cls is ModelStep:
            raise TypeError(f"only children of '{cls.__name__}' may be instantiated")
        return object.__new__(cls)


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

    def predict(self, X: np.array) -> np.array:
        """
        Makes predictions using the fitted estimator.

        Parameters:
            X: The input features.

        Returns:
            predictions: The predicted values.
        """
        assert self._check_is_fitted(), "Estimator is not fitted."
        if hasattr(self.modelcomponent, "predict"):
            return self.modelcomponent.predict(X)
        else:
            raise AttributeError("Estimator does not have 'predict' method.")

    def predict_proba(self, X: np.array) -> np.array:
        """
        Computes class probabilities using the fitted estimator.

        Parameters:
            X: The input features.

        Returns:
            probabilities: The class probabilities.
        """
        assert self._check_is_fitted(), "Estimator is not fitted."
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

    Attributes:
        transformer: The transformer object.
        _is_fitted (bool): Indicates whether the transformer has been fitted.

    Methods:
        fit(X, y): Fits the transformer to the data.
        transform(X): Applies the fitted transformer to the data.
        _check_is_fitted(): Checks if the transformer has been fitted.

    """

    def transform(self, X: np.array) -> np.array:
        """
        Applies the fitted transformer to the data.

        Parameters:
            X: The input data.

        Returns:
            transformed_data: The transformed data.

        Raises:
            AssertionError: If the transformer is not fitted.

        """
        assert self._check_is_fitted(), "Transformer is not fitted."
        return self.modelcomponent.transform(X)
