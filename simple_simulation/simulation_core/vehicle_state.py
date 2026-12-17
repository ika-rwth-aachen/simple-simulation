from dataclasses import dataclass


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
