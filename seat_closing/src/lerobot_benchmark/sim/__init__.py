"""ManiSkill / SAPIEN side of the benchmark: SeatSim on the vendored sd_v2 scenes (see docs/notes/sim.md).

Importing this package is cheap; the simulator stack is imported when a SeatSim is constructed.
"""
from lerobot_benchmark.sim.seat_sim import SeatSim, SimConfig, SimObservation

__all__ = ["SeatSim", "SimConfig", "SimObservation"]
