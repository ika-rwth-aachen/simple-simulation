from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, Self

from commonroad.common.solution import VehicleType
from vehiclemodels.parameters_vehicle1 import parameters_vehicle1
from vehiclemodels.parameters_vehicle2 import parameters_vehicle2
from vehiclemodels.parameters_vehicle3 import parameters_vehicle3

if TYPE_CHECKING:
    from simple_scenario import EgoConfiguration, Vehicle

EGO_ID: Final = "ego"

# How a vehicle is named in the configuration, the observations and the results: the
# ego by EGO_ID, an object vehicle by its vehicle_id in the scenario.
type VehicleId = Literal["ego"] | int

_MEDIUM = (VehicleType.BMW_320i, parameters_vehicle2)

# Vehicle type in the scenario -> its dynamics
_DYNAMICS = {
    "small": (VehicleType.FORD_ESCORT, parameters_vehicle1),
    "medium": _MEDIUM,
    "van": (VehicleType.VW_VANAGON, parameters_vehicle3),
    # The scenario only knows the dimensions
    "custom": _MEDIUM,
}


@dataclass(frozen=True)
class VehicleState:
    """
    What can be observed of a vehicle at one time step.

    x, y: Center of the vehicle.
    """

    x: float
    y: float
    delta: float
    v: float
    theta: float
    length: float
    width: float


@dataclass(frozen=True)
class VehicleParameters:
    """
    What does not change about a vehicle during a run.

    dynamics_type: Selects the parameters of the dynamics model.
    front_axle, rear_axle: Distances from the center of the vehicle.
    """

    dynamics_type: VehicleType
    length: float
    width: float
    front_axle: float
    rear_axle: float

    @classmethod
    def from_scenario(cls, vehicle: Vehicle | EgoConfiguration) -> Self:
        dynamics_type, get_parameters = _DYNAMICS[vehicle.config["vehicle_type_name"]]
        parameters = get_parameters()

        return cls(
            dynamics_type=dynamics_type,
            length=vehicle.length,
            width=vehicle.width,
            front_axle=parameters.a,
            rear_axle=parameters.b,
        )

    @property
    def wheelbase(self) -> float:
        return self.front_axle + self.rear_axle
