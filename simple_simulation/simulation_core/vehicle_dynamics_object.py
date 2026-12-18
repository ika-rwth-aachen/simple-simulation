from abc import ABC, abstractmethod

import numpy as np
from commonroad.geometry.shape import Rectangle

from simple_simulation.vehicle import VehicleState


class VehicleDynamicsObject(ABC):
    """
    A vehicle that moves from one time step to the next.
    """

    def __init__(self, initial_state: VehicleState) -> None:
        self._state = initial_state

    @abstractmethod
    def step(self, *args: float) -> None:
        """Move to the next time step."""

    @property
    def state(self) -> VehicleState:
        return self._state

    @property
    def shape(self) -> Rectangle:
        """The area that the vehicle covers at the moment."""
        state = self._state
        return Rectangle(
            state.length, state.width, np.array([state.x, state.y]), state.theta
        )
