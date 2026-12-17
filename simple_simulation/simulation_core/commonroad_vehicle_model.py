from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from commonroad.common.solution import VehicleModel
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics
from vehiclemodels.init_mb import init_mb

from .vehicle_dynamics_object import VehicleDynamicsObject

if TYPE_CHECKING:
    from simple_simulation.vehicle import VehicleParameters

    from .vehicle_state import VehicleState


class CommonRoadVehicleModel(VehicleDynamicsObject):
    """
    Dynamics of the CommonRoad vehicle models:

    ks: kinematic single-track model
    st: single-track model with tire slip
    mb: multi-body model, much slower than the others

    https://gitlab.lrz.de/tum-cps/commonroad-vehicle-models
    """

    def __init__(
        self,
        model_name: str,
        initial_state: VehicleState,
        dt: float,
        parameters: VehicleParameters,
    ) -> None:
        super().__init__(initial_state)

        self._dt = dt
        self._dynamics = VehicleDynamics.from_model(
            VehicleModel[model_name.upper()], parameters.dynamics_type
        )

        # The first values are the same in all models
        state = initial_state
        common_values = [state.x, state.y, state.delta, state.v, state.theta]
        # The scenario does not contain the yaw rate and the slip angle
        no_rotation = [0.0, 0.0]
        self._internal_state = np.array(
            {
                "ks": common_values,
                "st": common_values + no_rotation,
                "mb": init_mb(common_values + no_rotation, self._dynamics.parameters),
            }[model_name]
        )

    def step(self, delta_v: float, a: float) -> None:
        self._internal_state = self._dynamics.forward_simulation(
            self._internal_state, [delta_v, a], self._dt, throw=True
        )

        x, y, delta, v, theta = self._internal_state[:5]
        self._state = replace(self._state, x=x, y=y, delta=delta, v=v, theta=theta)
