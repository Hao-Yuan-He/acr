"""Benchmark task modules for reproducing all paper experiments."""

from .arithmetic import LEARNABLE_MOD_PAIRS, run_addition, run_mod_addition
from .chess import run_chess
from .hwf import run_hwf
from .judicial import run_judicial

__all__ = [
    "LEARNABLE_MOD_PAIRS",
    "run_addition",
    "run_chess",
    "run_hwf",
    "run_judicial",
    "run_mod_addition",
]
