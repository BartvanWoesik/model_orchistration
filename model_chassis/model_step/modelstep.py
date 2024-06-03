from abc import ABC, abstractmethod
from typing import Dict, AnyStr, List, Any
import numpy as np
class ModelStep(ABC):
    """
    Abstract base class for model steps.

    Attributes:
        name (str): The name of the model step.
    """

    def __init__(self, name: AnyStr, hyperparameters: Dict = None):
        """
        Initializes a new instance of the ModelStep class.

        Args:
            name (str): The name of the model step.
            hyperparameters (Dict, optional): The hyperparameters for the model step. Defaults to None.
        """
        self.name = name
        if hyperparameters is None:
            self.hyperparameters = {}
        else:
            self.hyperparameters = hyperparameters

    @abstractmethod
    def fit(self, X: np.array, y: List):
        """
        Fits the model step to the given input data.

        Args:
            X: The input features.
            y: The target variable.
        """
        pass

    @abstractmethod
    def _check_is_fitted(self):
        """
        Checks if the model step has been fitted.
        """
        pass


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

    def __init__(self, name: AnyStr, estimator: Any, hyperparameters: Dict = None):
        super().__init__(name, hyperparameters)
        self.estimator = estimator(**self.hyperparameters)
        self._is_fitted = False

    def fit(self, X: np.array, y: List):
        """
        Fits the estimator to the training data.

        Parameters:
            X: The input features.
            y: The target variable.

        Returns:
            self: The fitted estimator step.
        """
        self.estimator.fit(X, y)
        self._is_fitted = True

        return self

    def predict(self, X: np.array):
        """
        Makes predictions using the fitted estimator.

        Parameters:
            X: The input features.

        Returns:
            predictions: The predicted values.
        """
        assert self._check_is_fitted(), "Estimator is not fitted."
        if hasattr(self.estimator, 'predict'):
            return self.estimator.predict(X)
        else:
            raise AttributeError("Estimator does not have 'predict' method.")
    
    def predict_proba(self, X: np.array):
        """
        Computes class probabilities using the fitted estimator.

        Parameters:
            X: The input features.

        Returns:
            probabilities: The class probabilities.
        """
        assert self._check_is_fitted(), "Estimator is not fitted."
        if hasattr(self.estimator, 'predict_proba'):
            return self.estimator.predict_proba(X)
        else:
            raise AttributeError("Estimator does not have 'predict_proba' method.")
    
    def _check_is_fitted(self):
        """
        Checks if the estimator is fitted.

        Returns:
            is_fitted (bool): Indicates whether the estimator is fitted.
        """
        return self._is_fitted

   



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

    def __init__(self, name, transformer: Any, hyperparameters = None):
        super().__init__(name, hyperparameters)
        self.transformer = transformer(**self.hyperparameters)
        self._is_fitted = False

    def fit(self, X: np.array, y: List):
        """
        Fits the transformer to the data.

        Parameters:
            X: The input data.
            y: The target values.

        Returns:
            self: The fitted TransformerStep object.

        """
        self.transformer.fit(X, y)
        self._is_fitted = True
        return self

    def transform(self, X: np.array):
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
        return self.transformer.transform(X)
    
    def _check_is_fitted(self):
        """
        Checks if the transformer has been fitted.

        Returns:
            is_fitted (bool): True if the transformer is fitted, False otherwise.

        """
        return self._is_fitted

