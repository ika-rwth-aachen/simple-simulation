from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from simple_scenario import LaneletNetworkWrapper

    from .vehicle import VehicleId, VehicleState


@dataclass(frozen=True)
class Observation:
    """
    What a pilot gets to see at one time step.

    dt: Length of a time step in s.
    road: The same in every time step of a run.
    vehicles: The state of every vehicle by its id, including the one that the pilot
        drives.
    """

    dt: float
    road: LaneletNetworkWrapper
    vehicles: Mapping[VehicleId, VehicleState]
