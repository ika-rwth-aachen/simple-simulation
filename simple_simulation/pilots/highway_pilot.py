from __future__ import annotations

import numpy as np

from simple_scenario import LaneletNetworkWrapper

from simple_simulation.traffic_situation import TrafficSituation

from .acc import AdaptiveCruiseControl
from .aeb import EmergencyBraking
from .lane_change import LaneChangeAssist
from .lane_keeping import follow_lane
from .mpc_controller import MpcController
from .pilot import Pilot


class HighwayPilot(Pilot):
    """
    Keeps its lane and a timegap, passes slow vehicles and brakes in an emergency.

    Based on logic from: https://github.com/l3pilot/l3pilot-aeb-adf (MIT License)
    """

    def __init__(self, dt: float = 0.1, ego_id: str | int = "ego") -> None:
        super().__init__(dt, ego_id)

        self._mpc_controller = MpcController(self._dt, silent=True)
        self._acc = AdaptiveCruiseControl()
        self._aeb = EmergencyBraking(self._dt)
        self._lane_change_assist = LaneChangeAssist(
            self._dt, self._mpc_controller.n_horizon
        )

        self._road = None
        self._situation = None
        self._monitoring = {}

    @property
    def monitoring(self) -> dict[str, np.ndarray]:
        return {name: np.array(values) for name, values in self._monitoring.items()}

    def step(self, observation: dict) -> tuple[float, float]:
        # Assumption: The road does not change during a run.
        if self._road is None:
            self._road = LaneletNetworkWrapper(observation["road"]["lanelet_map"])
        road = self._road

        ego = observation["dynamic_objects"][self._ego_id]
        situation = TrafficSituation.perceive(
            observation, self._ego_id, road, previous=self._situation
        )
        self._situation = situation

        # Longitudinal control
        speed_limit = road.get_speed_limit_by_pos(ego["x"], ego["y"]) / 3.6
        target = self._acc.update(situation, speed_limit)
        emergency_a = self._aeb.update(ego["v"], target.lead, situation.lead_a)

        # Lateral control
        path = self._lane_change_assist.update(
            road, ego, situation, target, is_allowed=emergency_a is None
        )
        if path is None:
            ego_s, _ = road.from_cart_to_llt_frenet(
                situation.lanelet_id, ego["x"], ego["y"]
            )
            path = follow_lane(
                road,
                situation.lanelet_id,
                ego_s,
                target.velocity * self._dt,
                self._mpc_controller.n_horizon,
            )

        # The MPC controller expects -1 without a lead
        lead_gap, lead_v, thw = -1.0, -1.0, -1.0
        if target.lead is not None:
            lead_gap, lead_v, thw = target.lead.gap, target.lead.v, situation.thw

        delta_v, a = self._mpc_controller.make_step(
            [ego["x"], ego["y"], ego["delta"], ego["v"], ego["theta"], lead_gap],
            path.points,
            path.headings,
            target.velocity,
            lead_gap,
            lead_v,
        )

        if emergency_a is not None:
            a = emergency_a

        # Do not drive backwards
        if ego["v"] <= 0.1 and a < 0:
            a = 0.0

        mpc_prediction = self._mpc_controller.latest_prediction_buffer_entry
        self._monitor(
            **{f"ego_{name}": ego[name] for name in ("x", "y", "delta", "v", "theta")},
            delta_v=delta_v,
            a=a,
            ref_x=path.points[0, 0],
            ref_y=path.points[0, 1],
            ref_theta=path.headings[0],
            ref_velocity=target.velocity,
            timegap_control_active=target.lead is not None,
            lead_v=lead_v,
            min_timegap=self._acc.min_timegap(ego["v"]),
            thw=thw,
            aeb_active=emergency_a is not None,
            **{k: mpc_prediction[k][0] for k in ("cte", "dtheta", "dv", "dthw")},
        )

        return delta_v, a

    def _monitor(self, **values: float) -> None:
        for name, value in values.items():
            self._monitoring.setdefault(name, []).append(value)
