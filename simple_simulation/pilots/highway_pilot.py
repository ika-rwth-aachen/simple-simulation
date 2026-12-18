from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simple_simulation.traffic_situation import TrafficSituation

from .acc import AdaptiveCruiseControl
from .aeb import EmergencyBraking
from .highway_pilot_plots import save_monitor_plots
from .lane_change import LaneChangeAssist
from .lane_keeping import follow_lane
from .mpc_controller import MpcController
from .pilot import Pilot

if TYPE_CHECKING:
    from pathlib import Path

    from simple_simulation.observation import Observation
    from simple_simulation.vehicle import VehicleId, VehicleParameters


class HighwayPilot(Pilot):
    """
    Keeps its lane and a timegap, passes slow vehicles and brakes in an emergency.

    Based on logic from: https://github.com/l3pilot/l3pilot-aeb-adf (MIT License)
    """

    def __init__(
        self, dt: float, vehicle: VehicleParameters, vehicle_id: VehicleId
    ) -> None:
        super().__init__(dt, vehicle, vehicle_id)

        self._acc = AdaptiveCruiseControl()
        self._aeb = EmergencyBraking(self._dt)
        self._lane_change_assist = LaneChangeAssist(self._dt, MpcController.N_HORIZON)
        self._mpc_controller = MpcController(
            self._dt,
            vehicle,
            min_timegap=self._acc.MIN_TIMEGAP,
            min_gap=self._acc.MIN_GAP,
        )

        self._situation = None
        self._monitoring = {}

    @property
    def monitoring(self) -> dict[str, np.ndarray]:
        return {name: np.array(values) for name, values in self._monitoring.items()}

    @staticmethod
    def plot_monitoring(
        monitoring: dict[str, np.ndarray], directory: Path, name: str
    ) -> None:
        """
        Plot reference, timegap control, cross track error and heading.
        """
        save_monitor_plots(monitoring, directory, name)

    def step(self, observation: Observation) -> tuple[float, float]:
        road = observation.road
        ego = observation.vehicles[self._vehicle_id]
        situation = TrafficSituation.perceive(
            observation, self._vehicle_id, previous=self._situation
        )
        self._situation = situation

        # Longitudinal control
        speed_limit = road.get_speed_limit_by_pos(ego.x, ego.y) / 3.6
        target = self._acc.update(situation, speed_limit)
        emergency_a = self._aeb.update(ego.v, target.lead, situation.lead_a)

        # Lateral control
        path = self._lane_change_assist.update(
            road, ego, situation, target, is_allowed=emergency_a is None
        )
        if path is None:
            ego_s, _ = road.from_cart_to_llt_frenet(situation.lanelet_id, ego.x, ego.y)
            path = follow_lane(
                road,
                situation.lanelet_id,
                ego_s,
                target.velocity * self._dt,
                MpcController.N_HORIZON,
            )

        delta_v, a = self._mpc_controller.make_step(ego, path, target)

        if emergency_a is not None:
            a = emergency_a

        # Do not drive backwards
        if ego.v <= 0.1 and a < 0:
            a = 0.0

        errors = self._mpc_controller.errors
        has_lead = target.lead is not None
        self._monitor(
            ego_x=ego.x,
            ego_y=ego.y,
            ego_delta=ego.delta,
            ego_v=ego.v,
            ego_theta=ego.theta,
            delta_v=delta_v,
            a=a,
            ref_x=path.points[0, 0],
            ref_y=path.points[0, 1],
            ref_theta=path.headings[0],
            ref_velocity=target.velocity,
            timegap_control_active=has_lead,
            lead_v=target.lead.v if has_lead else -1.0,
            min_timegap=self._acc.min_timegap(ego.v),
            thw=situation.thw if has_lead else -1.0,
            aeb_active=emergency_a is not None,
            cte=abs(errors["cte"][0]),
            **{name: errors[name][0] for name in ("dtheta", "dv", "dthw")},
        )

        return delta_v, a

    def _monitor(self, **values: float) -> None:
        for name, value in values.items():
            self._monitoring.setdefault(name, []).append(value)
