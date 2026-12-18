from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from commonroad.geometry.shape import Rectangle
    from commonroad.scenario.lanelet import LaneletNetwork

    from simple_simulation.vehicle import VehicleId

    from .vehicle_state import VehicleState


@dataclass(frozen=True)
class Scene:
    """
    Everything that is visible at one time step of a run.
    """

    scenario_name: str
    time_step: int
    dt: float
    lanelet_network: LaneletNetwork
    goal: Rectangle
    vehicles: dict[VehicleId, VehicleState]
    termination_reason: str | None
