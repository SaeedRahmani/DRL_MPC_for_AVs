"""Evaluation harness for the MPC-RL intersection benchmark.

Import this package first. It makes the simulator in this checkout importable
(``src_ray_version/highway-env`` and ``src_ray_version/utils``) and stops if
Python would use another copy.

See ``EVAL.md`` at the repository root for the protocol.
"""
from benchmark._bootstrap import SIM_ROOT, SRC_ROOT, ensure_simulator

ensure_simulator()

__all__ = ["SIM_ROOT", "SRC_ROOT", "ensure_simulator"]
