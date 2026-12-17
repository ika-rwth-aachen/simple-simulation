from __future__ import annotations

from typing import TYPE_CHECKING

from .vehicle_dynamics_object import VehicleDynamicsObject

if TYPE_CHECKING:
    from .vehicle_state import VehicleState


class TrajectoryVehicleModel(VehicleDynamicsObject):
    """
    Follows its trajectory from the scenario.
    """

    def __init__(self, states: list[VehicleState]) -> None:
        """
        states: One state per time step, starting with time step 0.
        """
        super().__init__(states[0])
        self._next_states = iter(states[1:])

    def step(self) -> None:
        self._state = next(self._next_states)
