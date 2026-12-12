"""Validated reduced-order linear CPS, sensing energy and group semantics."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np


def finite_real(value: object, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and number < 0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def nonnegative_integer(value: object, name: str, *, positive: bool = False) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if number < (1 if positive else 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return number


@dataclass(frozen=True)
class Sensor:
    name: str
    state_index: int
    energy_j: float
    noise_variance: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("sensor name must be nonempty")
        nonnegative_integer(self.state_index, "state_index")
        finite_real(self.energy_j, "energy_j", nonnegative=True)
        finite_real(self.noise_variance, "noise_variance", positive=True)


@dataclass(frozen=True)
class SensorGroup:
    name: str
    members: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("group name must be nonempty")
        members = tuple(self.members)
        if not members or any(not isinstance(item, str) or not item.strip() for item in members):
            raise ValueError("group members must be nonempty sensor names")
        if len(members) != len(set(members)):
            raise ValueError("group members must be unique")
        object.__setattr__(self, "members", members)


@dataclass(frozen=True)
class LinearCPS:
    """x[k+1] = A x[k] + w[k], with positive-definite process covariance Q."""

    A: np.ndarray
    Q: np.ndarray
    sensors: tuple[Sensor, ...]
    groups: tuple[SensorGroup, ...]

    def __post_init__(self) -> None:
        A = np.array(self.A, dtype=float, copy=True)
        Q = np.array(self.Q, dtype=float, copy=True)
        if A.ndim != 2 or A.shape[0] < 1 or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a nonempty square matrix")
        if Q.shape != A.shape:
            raise ValueError("Q must match the state dimensions")
        if not np.isfinite(A).all() or not np.isfinite(Q).all():
            raise ValueError("A and Q must be finite")
        if not np.allclose(Q, Q.T, atol=1e-12, rtol=1e-12):
            raise ValueError("Q must be symmetric")
        if np.linalg.eigvalsh(Q).min() <= 0:
            raise ValueError("Q must be positive definite")

        sensors = tuple(self.sensors)
        groups = tuple(self.groups)
        if not sensors or not groups:
            raise ValueError("system needs sensors and candidate groups")
        names = {sensor.name for sensor in sensors}
        if len(names) != len(sensors):
            raise ValueError("sensor names must be unique")
        if any(sensor.state_index >= len(A) for sensor in sensors):
            raise ValueError("sensor state_index exceeds system dimension")
        if len({group.name for group in groups}) != len(groups):
            raise ValueError("group names must be unique")
        if any(not set(group.members).issubset(names) for group in groups):
            raise ValueError("group refers to unknown sensor")
        A.setflags(write=False)
        Q.setflags(write=False)
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "Q", Q)
        object.__setattr__(self, "sensors", sensors)
        object.__setattr__(self, "groups", groups)

    @property
    def dimension(self) -> int:
        return self.A.shape[0]

    @property
    def sensor_by_name(self) -> dict[str, Sensor]:
        return {sensor.name: sensor for sensor in self.sensors}

    def observation_model(self, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        if len(names) != len(set(names)):
            raise ValueError("observations cannot contain duplicate sensors")
        lookup = self.sensor_by_name
        if set(names) - set(lookup):
            raise ValueError("unknown observation sensor")
        H = np.zeros((len(names), self.dimension), dtype=float)
        R = np.zeros((len(names), len(names)), dtype=float)
        for i, name in enumerate(names):
            sensor = lookup[name]
            H[i, sensor.state_index] = 1.0
            R[i, i] = sensor.noise_variance
        return H, R

    def sensing_energy(self, names: tuple[str, ...]) -> float:
        lookup = self.sensor_by_name
        if len(names) != len(set(names)) or set(names) - set(lookup):
            raise ValueError("energy names must reference distinct known sensors")
        return float(sum(lookup[name].energy_j for name in names))
