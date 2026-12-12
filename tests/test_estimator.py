import numpy as np
import pytest

from cps_sensor_scheduler.estimator import predict, update, forecast_posterior_covariance


def test_joseph_update_reduces_uncertainty():
    x, P = predict(np.zeros(2), np.eye(2), np.eye(2), np.eye(2) * 0.01)
    H = np.array([[1.0, 0.0]])
    R = np.array([[0.05]])
    after, after_P = update(x, P, H, R, np.array([1.0]))
    assert after[0] > 0
    assert np.trace(after_P) < np.trace(P)
    assert np.linalg.eigvalsh(after_P).min() >= -1e-12
    np.testing.assert_allclose(after_P, forecast_posterior_covariance(P, H, R))


def test_idle_preserves_prior_and_does_not_fabricate_information():
    x = np.array([0.1, 0.2])
    P = np.eye(2)
    new_x, new_P = update(x, P, np.zeros((0, 2)), np.zeros((0, 0)), np.zeros(0))
    np.testing.assert_array_equal(new_x, x)
    np.testing.assert_array_equal(new_P, P)


def test_nonfinite_data_and_invalid_models_fail_closed():
    with pytest.raises(ValueError, match="finite"):
        update(np.zeros(1), np.eye(1), np.ones((1, 1)), np.eye(1), np.array([np.nan]))
    with pytest.raises(ValueError, match="positive definite"):
        update(np.zeros(1), np.eye(1), np.ones((1, 1)), np.zeros((1, 1)), np.ones(1))
    with pytest.raises(ValueError, match="positive semidefinite"):
        predict(np.zeros(1), np.array([[-1.0]]), np.eye(1), np.eye(1))
