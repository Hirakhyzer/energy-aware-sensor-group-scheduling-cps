import numpy as np
import pytest

from cps_sensor_scheduler.model import LinearCPS, Sensor, SensorGroup


def make_system():
    return LinearCPS(
        np.eye(2), np.eye(2) * 0.01,
        (Sensor("a", 0, 1.0, 0.1), Sensor("b", 1, 2.0, 0.2)),
        (SensorGroup("both", ("a", "b")),),
    )


def test_model_sensing_energy_and_measurements():
    system = make_system()
    H, R = system.observation_model(("b", "a"))
    np.testing.assert_array_equal(H, [[0, 1], [1, 0]])
    np.testing.assert_array_equal(np.diag(R), [0.2, 0.1])
    assert system.sensing_energy(("a", "b")) == 3


def test_system_matrices_are_defensive_snapshots():
    A = np.eye(2)
    system = LinearCPS(A, np.eye(2), (Sensor("a", 0, 1, 0.1),), (SensorGroup("g", ("a",)),))
    A[0, 0] = 999
    assert system.A[0, 0] == 1
    with pytest.raises(ValueError):
        system.A[0, 0] = 2


@pytest.mark.parametrize(("name", "index", "energy", "variance"), [
    ("a", -1, 1, 1), ("", 0, 1, 1), ("a", 0, float("nan"), 1),
    ("a", 0, -1, 1), ("a", 0, 1, 0), ("a", 0, 1, float("inf")),
    ("a", True, 1, 1),
])
def test_invalid_sensor_rejected(name, index, energy, variance):
    with pytest.raises(ValueError):
        Sensor(name, index, energy, variance)


def test_invalid_covariance_and_group_rejected():
    sensors = (Sensor("a", 0, 1, 0.1),)
    groups = (SensorGroup("g", ("a",)),)
    with pytest.raises(ValueError, match="positive definite"):
        LinearCPS(np.eye(2), np.zeros((2, 2)), sensors, groups)
    with pytest.raises(ValueError, match="unknown"):
        LinearCPS(np.eye(2), np.eye(2), sensors, (SensorGroup("g", ("missing",)),))
    with pytest.raises(ValueError, match="unique"):
        SensorGroup("bad", ("a", "a"))


def test_duplicate_sensor_observation_is_forbidden():
    with pytest.raises(ValueError, match="duplicate"):
        make_system().observation_model(("a", "a"))
