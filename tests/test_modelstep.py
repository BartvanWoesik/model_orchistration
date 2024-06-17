import pytest

from model_chassis.model_step.modelstep import NotFittedError


@pytest.mark.unit
class TestEstimatorStep:
    # Test case for fitting the estimator
    def test_estimator_step_fit(self, train_data, get_estimator_step):
        X, y = train_data
        step = get_estimator_step
        step.fit(X, y)
        assert step._is_fitted is True

    # Test case for making predictions
    def test_estimator_step_predict(self, train_data, get_estimator_step):
        X, y = train_data
        step = get_estimator_step
        step.fit(X, y)
        predictions = step.predict(X)
        assert len(predictions) == len(y)

    # Test case for computing class probabilities
    def test_estimator_step_predict_proba(self, train_data, get_estimator_step):
        X, y = train_data
        step = get_estimator_step
        step.fit(X, y)
        probabilities = step.predict_proba(X)
        assert len(probabilities) == len(y)

    # Test case for checking if the estimator is fitted
    def test_estimator_step_check_is_fitted(self, get_estimator_step):
        step = get_estimator_step
        assert step._check_is_fitted() is False

    def test_not_fitted_error(self, train_data, get_estimator_step):
        X, _ = train_data
        step = get_estimator_step
        with pytest.raises(NotFittedError):
            step.predict(X)
