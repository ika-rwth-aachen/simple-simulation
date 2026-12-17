from __future__ import annotations

from .pilot import Pilot


class DummyPilot(Pilot):
    """
    Neither steers nor accelerates.
    """

    def step(self, observation: dict) -> tuple[float, float]:  # noqa: ARG002
        return (0.0, 0.0)
