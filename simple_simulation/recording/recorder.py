from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import TracebackType
    from typing import Self

    from simple_simulation.simulation_core.scene import Scene


class Recorder(ABC):
    """
    Shows or stores the scenes of one run. Use it as a context manager, so that it is
    closed when the run fails.
    """

    @abstractmethod
    def record(self, scene: Scene) -> None:
        """Add the scene of the next time step."""

    @abstractmethod
    def close(self) -> None:
        """Finish the recording."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
