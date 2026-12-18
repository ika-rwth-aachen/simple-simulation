from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from simple_scenario import LaneletNetworkWrapper


@dataclass(frozen=True)
class ReferencePath:
    """
    Where to drive in the next time steps.

    points: x and y, one row per time step.
    headings: One value per time step.
    """

    points: np.ndarray
    headings: np.ndarray


def follow_lane(
    road: LaneletNetworkWrapper,
    lanelet_id: int,
    start_s: float,
    step_length: float,
    n_steps: int,
) -> ReferencePath:
    """
    The centerline of a lane after the position start_s. At the end of the lane, the
    last point is repeated.
    """
    s = start_s + np.linspace(step_length, (n_steps + 1) * step_length, n_steps)
    s = np.minimum(s, lane_length(road, lanelet_id))
    points = road.point_array_from_llt_frenet_to_cart(
        lanelet_id, np.column_stack((s, np.zeros(n_steps)))
    )

    return ReferencePath(points, road.heading_along_llt(lanelet_id, s))


def lane_length(road: LaneletNetworkWrapper, lanelet_id: int) -> float:
    return road.get_lanelet_by_id(lanelet_id).distance[-1]
