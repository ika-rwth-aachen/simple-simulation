from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from simple_simulation.traffic_situation import required_deceleration, time_headway

from .lane_keeping import ReferencePath, follow_lane, lane_length

if TYPE_CHECKING:
    from simple_scenario import LaneletNetworkWrapper

    from simple_simulation.traffic_situation import Neighbour, TrafficSituation
    from simple_simulation.vehicle import VehicleState

    from .acc import LongitudinalTarget


class LaneChangeAssist:
    """
    Changes to the left to pass a slow lead vehicle and back to the right afterwards.
    """

    DURATION = 4.0  # s
    WAITING_TIME = 5.0  # s between two lane changes

    MIN_VELOCITY = 60 / 3.6

    # When a change is useful
    SLOWED_DOWN_BY = 10.8 / 3.6  # Too slow: change to the left
    MAX_LEAD_THW = 4.0  # s
    ALMOST_REACHED = 3 / 3.6  # Fast enough: change to the right

    # When a lane is free
    MIN_GAP = 10.0  # m
    MIN_THW = 1.0  # s
    MAX_REAR_DECELERATION = -2.0  # m/s^2
    FREE_LEAD_GAP = 70.0  # m
    FREE_LEAD_THW = 3.0  # s

    def __init__(self, dt: float, n_steps: int) -> None:
        """
        n_steps: Number of time steps to plan ahead.
        """
        self._dt = dt
        self._n_steps = n_steps

        self._path = None
        self._target_lanelet_id = None
        self._time_since_last = math.inf

    def update(
        self,
        road: LaneletNetworkWrapper,
        ego: VehicleState,
        situation: TrafficSituation,
        target: LongitudinalTarget,
        is_allowed: bool,
    ) -> ReferencePath | None:
        """
        Return the path of the lane change, or None to stay in the lane.

        is_allowed: False aborts a lane change and prevents a new one.
        """
        if not is_allowed:
            self._path = None
        elif self._path is not None:
            remaining_path = self._get_remaining_path(road, ego, target.velocity)
            if remaining_path is not None:
                return remaining_path
            self._path = None
            self._time_since_last = -self._dt
        elif self._time_since_last > self.WAITING_TIME:
            target_lanelet_id = self._choose_lane(road, situation, target)
            if target_lanelet_id is not None and self._is_road_long_enough(
                road, ego, target_lanelet_id
            ):
                self._target_lanelet_id = target_lanelet_id
                self._path = self._plan(road, ego, situation.lanelet_id)
                return ReferencePath(
                    self._path.points[: self._n_steps],
                    self._path.headings[: self._n_steps],
                )

        self._time_since_last += self._dt
        return None

    def _choose_lane(
        self,
        road: LaneletNetworkWrapper,
        situation: TrafficSituation,
        target: LongitudinalTarget,
    ) -> int | None:
        """
        The id of the adjacent lanelet to change to, None to stay.
        """
        ego_v = situation.ego_v
        if ego_v < self.MIN_VELOCITY:
            return None

        lanes = road.find_available_neighbour_lanes(situation.lanelet_id)
        missing_velocity = target.velocity - ego_v
        lead = target.lead

        is_held_up = (
            lead is not None
            and lead.gap > 0
            and time_headway(lead.gap, ego_v) < self.MAX_LEAD_THW
        )
        if missing_velocity > self.SLOWED_DOWN_BY and is_held_up:
            if lanes.left_lane_available and self._is_lane_free(
                ego_v, situation.left_lead, situation.left_rear
            ):
                return lanes.left_lane_lanelet_id

        elif missing_velocity < self.ALMOST_REACHED:
            would_undertake = lead is not None and lead.v < target.velocity
            if (
                lanes.right_lane_available
                and not would_undertake
                and self._is_lane_free(
                    ego_v, situation.right_lead, situation.right_rear
                )
            ):
                return lanes.right_lane_lanelet_id

        return None

    def _is_lane_free(
        self, ego_v: float, lead: Neighbour | None, rear: Neighbour | None
    ) -> bool:
        """
        Whether an adjacent lane has enough space for the ego.
        """
        if lead is not None:
            thw = time_headway(lead.gap, ego_v)
            if lead.gap < self.MIN_GAP or thw < self.MIN_THW:
                return False
            if lead.gap < self.FREE_LEAD_GAP and thw < self.FREE_LEAD_THW:
                return False

        if rear is not None:
            thw = time_headway(rear.gap, rear.v)
            if rear.gap < self.MIN_GAP or thw < self.MIN_THW:
                return False
            deceleration, _ = required_deceleration(rear.gap, rear.v, ego_v)
            if deceleration < self.MAX_REAR_DECELERATION:
                return False

        return True

    def _is_road_long_enough(
        self, road: LaneletNetworkWrapper, ego: VehicleState, target_lanelet_id: int
    ) -> bool:
        s, _ = road.from_cart_to_llt_frenet(target_lanelet_id, ego.x, ego.y)
        return s + ego.v * self.DURATION <= lane_length(road, target_lanelet_id)

    def _plan(
        self, road: LaneletNetworkWrapper, ego: VehicleState, lanelet_id: int
    ) -> ReferencePath:
        """
        Keep the velocity and change the lateral position with a 5th order polynomial.
        """
        start_s, _ = road.from_cart_to_ref_frenet(ego.x, ego.y)
        end_s = start_s + ego.v * self.DURATION

        def lateral_position(llt_id: int, s: float) -> float:
            x, y = road.from_llt_frenet_to_cart(llt_id, s, 0.0)
            return road.from_cart_to_ref_frenet(x, y)[1]

        start_t = lateral_position(lanelet_id, start_s)
        end_t = lateral_position(self._target_lanelet_id, end_s)

        time = np.arange(0, self.DURATION + self._dt, self._dt)
        # No lateral velocity and acceleration at both ends
        progress = time / self.DURATION
        share = 10 * progress**3 - 15 * progress**4 + 6 * progress**5

        points = road.point_array_from_ref_frenet_to_cart(
            np.column_stack(
                (start_s + ego.v * time, start_t + (end_t - start_t) * share)
            )
        )
        dx, dy = np.diff(points, axis=0).T
        headings = np.arctan2(dy, dx)

        return ReferencePath(points, np.concatenate((headings[:1], headings)))

    def _get_remaining_path(
        self, road: LaneletNetworkWrapper, ego: VehicleState, velocity: float
    ) -> ReferencePath | None:
        lanelet_id = self._target_lanelet_id
        ego_s, _ = road.from_cart_to_llt_frenet(lanelet_id, ego.x, ego.y)
        path_s = road.point_array_from_cart_to_llt_frenet(
            lanelet_id, self._path.points
        )[:, 0]

        is_ahead = path_s >= ego_s
        points = self._path.points[is_ahead][: self._n_steps]
        headings = self._path.headings[is_ahead][: self._n_steps]
        if len(points) == 0:
            return None

        n_missing = self._n_steps - len(points)
        if n_missing > 0:
            extension = follow_lane(
                road, lanelet_id, path_s[-1], velocity * self._dt, n_missing
            )
            points = np.concatenate((points, extension.points))
            headings = np.concatenate((headings, extension.headings))

        return ReferencePath(points, headings)
