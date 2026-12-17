from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from simple_simulation.vehicle import VehicleParameters


class Pilot(ABC):
    """
    Drives exactly one vehicle.
    """

    def __init__(
        self, dt: float, vehicle: VehicleParameters, ego_id: str | int = "ego"
    ) -> None:
        """
        vehicle: The vehicle to drive.
        ego_id: Its id in the observations.
        """
        self._dt = dt
        self._vehicle = vehicle
        self._ego_id = ego_id

    @property
    def monitoring(self) -> dict[str, np.ndarray]:
        """
        The values that the pilot recorded at every time step, empty by default.
        """
        return {}

    @abstractmethod
    def step(self, observation: dict) -> tuple[float, float]:
        """
        Decide on the steering rate (rad/s) and the acceleration (m/s^2).
        """
