from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

    from simple_simulation.observation import Observation
    from simple_simulation.vehicle import VehicleId, VehicleParameters


class Pilot(ABC):
    """
    Drives exactly one vehicle.
    """

    def __init__(
        self, dt: float, vehicle: VehicleParameters, vehicle_id: VehicleId
    ) -> None:
        """
        vehicle: The vehicle to drive.
        vehicle_id: Its id in the observations, EGO_ID for the ego.
        """
        self._dt = dt
        self._vehicle = vehicle
        self._vehicle_id = vehicle_id

    @property
    def monitoring(self) -> dict[str, np.ndarray]:
        """
        The values that the pilot recorded at every time step, empty by default.
        """
        return {}

    @staticmethod  # noqa: B027 (Overriding it is optional)
    def plot_monitoring(
        monitoring: dict[str, np.ndarray], directory: Path, name: str
    ) -> None:
        """
        Plot what a pilot of this class recorded in monitoring during one run. Every
        plot goes to directory as <name>_<plot>.png. Called by SimulationResult.plot()
        after the run, without an instance of the pilot. Plots nothing by default,
        because only the pilot knows what its values mean.
        """

    @abstractmethod
    def step(self, observation: Observation) -> tuple[float, float]:
        """
        Decide on the steering rate (rad/s) and the acceleration (m/s^2). Called once
        per time step with what the pilot sees in it, starting with time step 0.
        """
