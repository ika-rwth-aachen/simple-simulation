from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy


class Pilot(ABC):
    """
    Drives exactly one vehicle.
    """

    def __init__(self, dt: float, ego_id: str | int = "ego") -> None:
        self._dt = dt
        self._ego_id = ego_id

        # Monitoring
        self._state_list = []
        self._action_list = []

    @property
    def state_list(self) -> list:
        return deepcopy(self._state_list)

    @property
    def action_list(self) -> list:
        return deepcopy(self._action_list)

    @abstractmethod
    def step(self, observation: dict) -> tuple[float, float]:
        """
        Decide on the steering rate (rad/s) and the acceleration (m/s^2).
        """
