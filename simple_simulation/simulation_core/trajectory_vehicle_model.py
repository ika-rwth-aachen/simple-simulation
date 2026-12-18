from __future__ import annotations

from typing import TYPE_CHECKING

from .vehicle_dynamics_object import VehicleDynamicsObject

if TYPE_CHECKING:
    from simple_simulation.vehicle import VehicleState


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
        next_state = next(self._next_states, None)
        if next_state is None:
            msg = "The trajectory of a vehicle ends before the run does."
            raise ValueError(msg)
        self._state = next_state
