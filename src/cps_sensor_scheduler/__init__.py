"""Simulation-only energy-aware sensor group scheduling for cyber-physical systems."""
from .model import LinearCPS, Sensor, SensorGroup
from .scheduler import SchedulerConfig, select_action
from .simulation import Outage, ScenarioConfig, run_comparison
from .statistics import PairedBootstrap, paired_bootstrap, paired_seed_sweep

__all__ = [
    "LinearCPS", "Sensor", "SensorGroup", "SchedulerConfig",
    "select_action", "Outage", "ScenarioConfig", "run_comparison",
    "PairedBootstrap", "paired_bootstrap", "paired_seed_sweep",
]
__version__ = "0.2.0"
