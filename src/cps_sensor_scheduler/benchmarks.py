"""Small, explicit, synthetic CPS benchmark used for paired comparisons."""
from __future__ import annotations

import numpy as np

from .model import LinearCPS, Sensor, SensorGroup


def coupled_process() -> LinearCPS:
    """Illustrative three-state coupled process, not an identified physical plant."""
    A = np.array([
        [0.96, 0.03, 0.00],
        [0.01, 0.93, 0.04],
        [0.00, 0.025, 0.95],
    ])
    Q = np.diag([0.0025, 0.0035, 0.0025])
    sensors = (
        Sensor("pressure", 0, energy_j=0.60, noise_variance=0.040),
        Sensor("flow", 1, energy_j=0.80, noise_variance=0.050),
        Sensor("level", 2, energy_j=0.40, noise_variance=0.035),
        Sensor("flow_backup", 1, energy_j=0.35, noise_variance=0.070),
    )
    groups = (
        SensorGroup("process-core", ("pressure", "flow")),
        SensorGroup("downstream", ("flow", "level")),
        SensorGroup("low-power", ("pressure", "level")),
        SensorGroup("redundant-flow", ("flow", "flow_backup")),
        SensorGroup("backup-coverage", ("flow_backup", "level")),
    )
    return LinearCPS(A=A, Q=Q, sensors=sensors, groups=groups)
