from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simple_simulation.traffic_situation import required_deceleration

if TYPE_CHECKING:
    from simple_simulation.traffic_situation import Neighbour


class EmergencyBraking:
    """
    Autonomous emergency braking (AEB) in two stages.
    """

    # It starts below a TTC that depends on the velocity of the ego
    VELOCITIES = np.array([*range(0, 151, 10), 250]) / 3.6
    MIN_TTC_MOVING_LEAD = (0.85, 0.85, 0.9, 0.95, 1.1, 1.2, 1.3, 1.4) + 9 * (1.5,)
    MIN_TTC_STANDING_LEAD = (0.75, 0.75, 0.8, 0.95, 1.1, 1.2) + 11 * (1.4,)

    STAGE_1_DURATION = 0.4  # s
    STAGE_1_LIMIT = -4.0  # m/s^2
    STAGE_2_LIMIT = -6.0  # m/s^2

    def __init__(self, dt: float) -> None:
        self._dt = dt
        self._active_time = 0.0

    def update(
        self, ego_v: float, lead: Neighbour | None, lead_a: float
    ) -> float | None:
        """
        Return the acceleration to apply, or None if no emergency braking is needed.

        lead: The vehicle that the ego keeps a timegap to.
        """
        if lead is None:
            self._active_time = 0.0
            return None

        deceleration, ttc = required_deceleration(lead.gap, ego_v, lead.v, lead_a)
        min_ttc = np.interp(
            ego_v,
            self.VELOCITIES,
            self.MIN_TTC_MOVING_LEAD if lead.v > 1 else self.MIN_TTC_STANDING_LEAD,
        )

        if self._active_time > 0:
            is_lead_driving_away = lead.v > ego_v and lead.v > 0 and lead_a > 0
            is_needed = not (
                is_lead_driving_away and ttc > min_ttc and deceleration > -1
            )
        else:
            is_needed = ttc < min_ttc or deceleration < self.STAGE_1_LIMIT

        if not is_needed:
            self._active_time = 0.0
            return None

        self._active_time += self._dt

        if self._active_time <= self.STAGE_1_DURATION:
            return max(self.STAGE_1_LIMIT, deceleration)
        if lead.v > 0:
            # Now it is serious, brake harder than needed
            return max(self.STAGE_2_LIMIT, 1.1 * deceleration)
        return self.STAGE_2_LIMIT
