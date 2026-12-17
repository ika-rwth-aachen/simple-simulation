from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from commonroad.common.solution import VehicleModel
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics

from .vehicle_dynamics_object import VehicleDynamicsObject

if TYPE_CHECKING:
    from simple_simulation.vehicle import VehicleParameters

    from .vehicle_state import VehicleState


class CommonRoadVehicleModel(VehicleDynamicsObject):
    """
    Dynamics of the CommonRoad vehicle models.
    """

    def __init__(
        self, initial_state: VehicleState, dt: float, parameters: VehicleParameters
    ) -> None:
        super().__init__(initial_state)

        self._dt = dt
        self._dynamics = VehicleDynamics.from_model(
            VehicleModel.KS, parameters.dynamics_type
        )
        self._internal_state = np.array(
            [
                initial_state.x,
                initial_state.y,
                initial_state.delta,
                initial_state.v,
                initial_state.theta,
            ]
        )

    def step(self, delta_v: float, a: float) -> None:
        self._internal_state = self._dynamics.forward_simulation(
            self._internal_state, [delta_v, a], self._dt, throw=True
        )

        x, y, delta, v, theta = self._internal_state
        self._state = replace(self._state, x=x, y=y, delta=delta, v=v, theta=theta)
