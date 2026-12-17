from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

from .recorder import Recorder
from .scene_painter import ScenePainter

if TYPE_CHECKING:
    from simple_simulation.simulation_core.scene import Scene


class LiveWindow(Recorder):
    """
    Shows a run in a window while it is simulated. Needs a display.
    """

    def __init__(self) -> None:
        self._painter = ScenePainter()

    def record(self, scene: Scene) -> None:
        cv2.imshow(scene.scenario_name, self._painter.paint(scene))
        cv2.waitKey(1)

    def close(self) -> None:
        self._painter.close()
        cv2.destroyAllWindows()
