from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import matplotlib.pyplot as plt
import numpy as np
from commonroad.geometry.shape import Rectangle
from commonroad.visualization.draw_params import (
    LaneletNetworkParams,
    LaneletParams,
    ShapeParams,
)
from matplotlib.text import Text

from simple_simulation.vehicle import EGO_ID

from .situation_renderer import SituationRenderer

if TYPE_CHECKING:
    from simple_simulation.simulation_core.scene import Scene


class ScenePainter:
    """
    Paints scenes as images (height, width, BGR).
    """

    FIGURE_SIZE = (9, 9)
    ID_FONTSIZE = 2

    # Visible range around the ego in m (maybe not adapted to all road widths)
    VISIBLE_RANGE_X = 300
    VISIBLE_RANGE_Y = 25

    def __init__(self) -> None:
        self._figure, ax = plt.subplots()
        self._renderer = SituationRenderer(ax=ax)

    def paint(self, scene: Scene) -> np.ndarray:
        scene.lanelet_network.draw(
            self._renderer,
            LaneletNetworkParams(lanelet=LaneletParams(fill_lanelet=False)),
        )
        self._draw_rectangle(scene.goal, "red", zorder=20)

        for vehicle_id, vehicle in scene.vehicles.items():
            self._draw_rectangle(
                Rectangle(
                    vehicle.length,
                    vehicle.width,
                    np.array([vehicle.x, vehicle.y]),
                    vehicle.theta,
                ),
                "blue" if vehicle_id == EGO_ID else "green",
                zorder=30,
            )
            self._renderer.static_artists.append(
                Text(
                    vehicle.x,
                    vehicle.y,
                    f"{vehicle_id} | {vehicle.v * 3.6:.0f} km/h",
                    fontsize=self.ID_FONTSIZE,
                    zorder=31,
                )
            )

        image = self._renderer.render(
            mode="rgb_array",
            figsize=self.FIGURE_SIZE,
            plot_limits=self._plot_limits(scene),
        )
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)

        cv2.putText(
            image,
            f"{scene.time_step} ({scene.time_step * scene.dt:.1f}s) {scene.termination_reason or ''}",
            (0, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color=[0, 0, 0],
            thickness=1,
            lineType=cv2.LINE_AA,
        )

        return image

    def close(self) -> None:
        plt.close(self._figure)

    def _draw_rectangle(self, rectangle: Rectangle, color: str, zorder: int) -> None:
        rectangle.draw(
            self._renderer,
            ShapeParams(facecolor=color, edgecolor=color, zorder=zorder),
        )

    def _plot_limits(self, scene: Scene) -> list[float]:
        ego = scene.vehicles[EGO_ID]
        dx = self.VISIBLE_RANGE_X * np.cos(ego.theta)
        dy = self.VISIBLE_RANGE_Y * np.sin(ego.theta + np.pi / 2)

        return [ego.x - dx, ego.x + dx, ego.y - dy, ego.y + dy]
