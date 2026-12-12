"""Simulation-only energy-aware sensor group scheduling for cyber-physical systems."""
from .model import LinearCPS, Sensor, SensorGroup
from .scheduler import SchedulerConfig, select_action
from .simulation import Outage, ScenarioConfig, run_comparison

__all__ = [
    "LinearCPS", "Sensor", "SensorGroup", "SchedulerConfig",
    "select_action", "Outage", "ScenarioConfig", "run_comparison",
]
__version__ = "0.1.0"
