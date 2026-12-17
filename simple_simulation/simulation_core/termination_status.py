from dataclasses import dataclass, field, asdict


@dataclass
class TerminationStatus:
    is_offroad: bool = field(default=False)
    is_collision: bool = field(default=False)
    is_time_out: bool = field(default=False)
    is_goal_reached: bool = field(default=False)
    is_standstill: bool = field(default=False)

    collision_obj_id: int = field(default=None)

    def asdict(self) -> dict:
        return asdict(self)

    def is_terminated(self) -> bool:
        return self.reason is not None

    @property
    def reason(self) -> str | None:
        """
        The first reason that applies, in the order of the fields.
        """
        reasons = (
            "is_offroad",
            "is_collision",
            "is_time_out",
            "is_goal_reached",
            "is_standstill",
        )
        return next((name for name in reasons if getattr(self, name)), None)
