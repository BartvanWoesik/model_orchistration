from typing import Any, Self

from numpy import ndarray


class NotFittedError(Exception):
    """Exception raised when an Step is not fitted."""

    def __init__(self, step_name: str):
        message: str = "Step is not fitted."
        self.step_name = step_name
        self.message = f"{message} Step: {step_name}"
        super().__init__(self.message)


class ModelStep:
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
    ):
        """
        Initializes a new instance of the ModelStep class.

        Args:
            name (str): The name of the model step.
            hyperparameters (Dict, optional): The hyperparameters for the model step. Defaults to None.
        """
        self.name: str = name
        self._is_fitted: bool = False
        if hyperparameters is None:
            hyperparameters = {}

        self.hyperparameters: dict = hyperparameters
        self.modelcomponent = modelcomponent(**self.hyperparameters)

    def fit(self, X: ndarray, y: list) -> Self:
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

    # def predict(self, X: ndarray) -> ndarray:
    #     """
    #     Makes predictions using the fitted estimator.

    #     Parameters:
    #         X: The input features.

    #     Returns:
    #         predictions: The predicted values.
    #     """
    #     if not self._check_is_fitted():
    #         raise NotFittedError(self.name)
    #     if hasattr(self.modelcomponent, "predict"):
    #         return self.modelcomponent.predict(X)
    #     else:
    #         raise AttributeError("Estimator does not have 'predict' method.")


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
        return self.modelcomponent.transform(X)
