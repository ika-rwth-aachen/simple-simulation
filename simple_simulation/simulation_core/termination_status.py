from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TerminationStatus:
    """
    Which reasons to end the run apply.
    """

    off_road: bool = False
    collision: bool = False
    timeout: bool = False
    goal_reached: bool = False
    standstill: bool = False

    collision_vehicle_id: int | None = None

    @property
    def reason(self) -> str | None:
        """
        The reason that counts: the first one that applies in this order.
        """
        reasons = ("off_road", "collision", "timeout", "goal_reached", "standstill")
        return next((name for name in reasons if getattr(self, name)), None)
