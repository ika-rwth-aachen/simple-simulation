from __future__ import annotations

from typing import TYPE_CHECKING

from .pilot import Pilot

if TYPE_CHECKING:
    from simple_simulation.observation import Observation


class DummyPilot(Pilot):
    """
    Neither steers nor accelerates.
    """

    def step(self, observation: Observation) -> tuple[float, float]:  # noqa: ARG002
        return (0.0, 0.0)
