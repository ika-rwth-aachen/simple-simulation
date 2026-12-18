from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from .observation import Observation
    from .vehicle import VehicleId


@dataclass(frozen=True)
class Neighbour:
    """
    The closest vehicle in one direction.

    gap: Distance along the road from bumper to bumper. Negative if the vehicles are
        side by side.
    """

    vehicle_id: VehicleId
    gap: float
    v: float


@dataclass(frozen=True)
class TrafficSituation:
    """
    The vehicles around one vehicle, here called ego, and the distances to them.

    lead_a: Acceleration of the lead vehicle, 0 if it is not known.
    """

    ego_v: float
    lanelet_id: int
    lead: Neighbour | None = None
    lead_a: float = 0.0
    left_lead: Neighbour | None = None
    left_rear: Neighbour | None = None
    right_lead: Neighbour | None = None
    right_rear: Neighbour | None = None

    @classmethod
    def perceive(
        cls,
        observation: Observation,
        vehicle_id: VehicleId,
        previous: Self | None = None,
    ) -> Self:
        """
        vehicle_id: The vehicle whose situation it is, the ego here.
        previous: The situation one time step ago. Needed for the acceleration of the
            lead vehicle.
        """
        road = observation.road
        # find_surrounding_vehicles() of simple-scenario only takes the vehicles as
        # dicts with x and y. It adds the lanelet id to these dicts and returns the
        # dicts that it found. This is the only place that converts the vehicles, and
        # the dicts are new ones, so the observation stays unchanged. They carry the
        # id to find the vehicle again.
        others = {
            other_id: {"x": other.x, "y": other.y, "id": other_id}
            for other_id, other in observation.vehicles.items()
            if other_id != vehicle_id
        }
        ego = observation.vehicles[vehicle_id]
        ego_s, _ = road.from_cart_to_ref_frenet(ego.x, ego.y)

        def to_neighbour(found: dict | None) -> Neighbour | None:
            if found is None:
                return None
            other_id = found["id"]
            other = observation.vehicles[other_id]
            s, _ = road.from_cart_to_ref_frenet(other.x, other.y)
            gap = abs(s - ego_s) - (other.length + ego.length) / 2
            return Neighbour(other_id, gap, other.v)

        surrounding = road.find_surrounding_vehicles(ego.x, ego.y, others)
        lead = to_neighbour(surrounding.lead)

        lead_a = 0.0
        if (
            lead is not None
            and previous is not None
            and previous.lead is not None
            and previous.lead.vehicle_id == lead.vehicle_id
        ):
            lead_a = (lead.v - previous.lead.v) / observation.dt

        return cls(
            ego_v=ego.v,
            lanelet_id=road.find_lanelet_id_by_position(ego.x, ego.y),
            lead=lead,
            lead_a=lead_a,
            left_lead=to_neighbour(surrounding.left_lead),
            left_rear=to_neighbour(surrounding.left_rear),
            right_lead=to_neighbour(surrounding.right_lead),
            right_rear=to_neighbour(surrounding.right_rear),
        )

    @property
    def dhw(self) -> float:
        """
        Distance headway to the lead vehicle in m, 0 in a collision, infinite without one.
        """
        return math.inf if self.lead is None else max(0.0, self.lead.gap)

    @property
    def thw(self) -> float:
        """
        Time headway to the lead vehicle in s.
        """
        return time_headway(self.dhw, self.ego_v)

    @property
    def ttc(self) -> float:
        """
        Time to collision with the lead vehicle in s at constant velocities.
        """
        if self.lead is None or self.ego_v <= self.lead.v:
            return math.inf
        return self.dhw / (self.ego_v - self.lead.v)


def time_headway(gap: float, rear_v: float) -> float:
    """
    Time until the rear vehicle has covered the gap.
    """
    if rear_v > 0.1:
        return gap / rear_v
    # Avoid the division by very small velocities
    return math.inf if gap > 0 else 0.0


def required_deceleration(
    gap: float, rear_v: float, lead_v: float, lead_a: float = 0.0
) -> tuple[float, float]:
    """
    The acceleration (<= 0) that the rear vehicle needs to just avoid the crash, and the
    time until the crash if it does nothing (infinite if there is none). In a collision,
    no deceleration is enough.

    The braking of the lead is only considered if it is stronger than 1 m/s^2.
    """
    if gap <= 0:
        return -math.inf, 0.0

    dv = rear_v - lead_v

    if lead_a < -1:
        root = (dv / lead_a) ** 2 - 2 * gap / lead_a
        # The positive solution of gap = dv * t - lead_a / 2 * t^2
        ttc = math.sqrt(root) + dv / lead_a if root >= 0 else math.inf
    elif dv > 0:
        ttc = gap / dv
    else:
        ttc = math.inf

    if math.isinf(ttc):
        return 0.0, ttc

    v_at_crash = lead_v + (lead_a * ttc if lead_a < -1 else 0.0)
    return (v_at_crash - rear_v) / ttc, ttc
