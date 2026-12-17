from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from simple_simulation.traffic_situation import time_headway

if TYPE_CHECKING:
    from simple_simulation.traffic_situation import Neighbour, TrafficSituation


@dataclass(frozen=True)
class LongitudinalTarget:
    """
    velocity: The velocity to reach without a lead.
    lead: The vehicle to keep the timegap to, None if the velocity counts.
    """

    velocity: float
    lead: Neighbour | None


class AdaptiveCruiseControl:
    """
    Decides between velocity control and timegap control.
    """

    MIN_TIMEGAP = 1.6  # s
    MIN_GAP = 3.0  # m

    def __init__(self) -> None:
        # Safer at the start, because there could already be a close lead vehicle. If
        # not, it will be deactivated right away.
        self._timegap_control_active = True

    def min_timegap(self, v: float) -> float:
        """The timegap to keep at a velocity."""
        return self.MIN_TIMEGAP + (self.MIN_GAP / v if v > 0 else 0.0)

    def update(
        self, situation: TrafficSituation, speed_limit: float
    ) -> LongitudinalTarget:
        velocity = speed_limit
        # Avoid undertaking
        if situation.left_lead is not None:
            velocity = min(velocity, situation.left_lead.v)

        self._timegap_control_active = self._needs_timegap_control(situation, velocity)

        return LongitudinalTarget(
            velocity, situation.lead if self._timegap_control_active else None
        )

    def _needs_timegap_control(
        self, situation: TrafficSituation, velocity: float
    ) -> bool:
        lead = situation.lead
        if lead is None:
            return False

        ego_v = situation.ego_v
        thw = time_headway(lead.gap, ego_v)
        min_timegap = self.min_timegap(ego_v)

        if self._timegap_control_active:
            # Only stop if the lead is faster than the ego wants to be
            return lead.v < velocity or (thw <= min_timegap and ego_v <= velocity)
        # The ego can only be slower and too close in the first time step, when timegap
        # control is active anyway
        return thw < min_timegap and ego_v > velocity
