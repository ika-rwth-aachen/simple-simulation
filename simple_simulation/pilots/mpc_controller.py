from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import casadi
import do_mpc
import numpy as np

if TYPE_CHECKING:
    import casadi.tools as castools

    from simple_simulation.vehicle import VehicleParameters

    from .acc import LongitudinalTarget
    from .lane_keeping import ReferencePath

# Stands for the gap and the velocity of the lead if there is none
NO_LEAD = -1.0


@dataclass(frozen=True)
class CostWeights:
    """
    Weights of the squared errors in the cost function, see MpcController.errors.
    """

    cte: float = 1.0
    dtheta: float = 1.0
    dv: float = 1.0
    dthw: float = 10.0


class MpcController:
    """
    Model predictive control (MPC) of steering rate and acceleration.
    """

    N_HORIZON = 15  # time steps

    # Constraints
    MAX_STEERING_ANGLE = np.deg2rad(45)
    MAX_STEERING_RATE = np.deg2rad(1)
    MAX_V = 150 / 3.6
    MAX_A = 4.0

    # Penalties for changes from one time step to the next
    STEERING_RATE_PENALTY = 1e2
    ACCELERATION_PENALTY = 1.0

    def __init__(
        self,
        dt: float,
        vehicle: VehicleParameters,
        min_timegap: float,
        min_gap: float,
        weights: CostWeights | None = None,
        use_ma27: bool = False,
    ) -> None:
        """
        min_timegap, min_gap: Keep the sum of both to a lead vehicle (s and m).
        use_ma27: Use MA27 as the linear solver, which needs the HSL library.
        """
        self._dt = dt
        self._vehicle = vehicle
        self._min_timegap = min_timegap
        self._min_gap = min_gap
        self._weights = weights or CostWeights()
        self._use_ma27 = use_ma27

        # Values of the time-varying parameters, one per time step of the horizon
        self._reference = {}

        self._is_first_step = True
        self._model = self._create_model()
        self._mpc = self._create_mpc()

    def make_step(
        self, ego: dict, path: ReferencePath, target: LongitudinalTarget
    ) -> tuple[float, float]:
        """
        Return the steering rate and the acceleration for the next time step.

        ego: State of the ego with x, y (its center), delta, v and theta.
        path: One point per time step of the horizon.
        """
        gap, lead_v = NO_LEAD, NO_LEAD
        if target.lead is not None:
            gap, lead_v = target.lead.gap, target.lead.v

        self._reference = {
            "p_x_set": path.points[:, 0],
            "p_y_set": path.points[:, 1],
            "theta_set": path.headings,
            "v_set": np.full(self.N_HORIZON, target.velocity),
            "initial_dhw": np.full(self.N_HORIZON, gap),
            "lead_v_pred": np.full(self.N_HORIZON, lead_v),
        }

        rear_axle = self._vehicle.rear_axle
        state = np.array(
            [
                ego["x"] - rear_axle * np.cos(ego["theta"]),
                ego["y"] - rear_axle * np.sin(ego["theta"]),
                ego["delta"],
                ego["v"],
                ego["theta"],
                gap,
            ]
        ).reshape(-1, 1)
        if self._is_first_step:
            self._mpc.x0 = state
            self._mpc.set_initial_guess()
            self._is_first_step = False

        delta_v, a = self._mpc.make_step(state)[:, 0]
        return delta_v, a

    @property
    def errors(self) -> dict[str, np.ndarray]:
        """
        What the last step minimized, one value per time step of the horizon.

        cte: Cross track error of the center of the vehicle to the path in m.
        dtheta: Heading error in rad.
        dv: Velocity error in m/s. Does not count with a lead.
        dthw: Error of the THW in s, 0 without a lead.
        cost: Weighted sum of the squares.
        """
        return {
            name: np.array(self._mpc.data.prediction(("_aux", name))).reshape(-1)
            for name in ("cte", "dtheta", "dv", "dthw", "cost")
        }

    def _create_model(self) -> do_mpc.model.Model:
        """
        Kinematic single-track model. Its position is the rear axle, the path is meant
        for the center of the vehicle.
        """
        model = do_mpc.model.Model("continuous")

        # States
        x = model.set_variable("_x", "p_x")
        y = model.set_variable("_x", "p_y")
        delta = model.set_variable("_x", "delta")  # steering angle
        v = model.set_variable("_x", "v")
        theta = model.set_variable("_x", "theta")  # heading
        dhw = model.set_variable("_x", "dhw")  # gap to the lead or NO_LEAD

        # Control inputs
        delta_v = model.set_variable("_u", "delta_v")  # steering rate
        a = model.set_variable("_u", "a")  # longitudinal acceleration

        # Reference, different in each time step of the horizon
        x_set = model.set_variable("_tvp", "p_x_set")
        y_set = model.set_variable("_tvp", "p_y_set")
        theta_set = model.set_variable("_tvp", "theta_set")
        v_set = model.set_variable("_tvp", "v_set")
        # The current gap, constant over the horizon
        initial_dhw = model.set_variable("_tvp", "initial_dhw")
        lead_v_pred = model.set_variable("_tvp", "lead_v_pred")
        is_without_lead = initial_dhw == NO_LEAD

        model.set_rhs("p_x", v * casadi.cos(theta))
        model.set_rhs("p_y", v * casadi.sin(theta))
        model.set_rhs("delta", delta_v)
        model.set_rhs("v", a)
        model.set_rhs("theta", (v / self._vehicle.wheelbase) * casadi.tan(delta))
        model.set_rhs("dhw", casadi.if_else(is_without_lead, 0.0, lead_v_pred - v))

        # The only formulation of the errors, for the solver and for the monitoring.
        # https://en.wikipedia.org/wiki/Distance_from_a_point_to_a_line
        dx = x_set - (x + self._vehicle.rear_axle * casadi.cos(theta))
        dy = y_set - (y + self._vehicle.rear_axle * casadi.sin(theta))
        cte = casadi.cos(theta_set) * dy - casadi.sin(theta_set) * dx
        dtheta = casadi.atan2(
            casadi.sin(theta - theta_set), casadi.cos(theta - theta_set)
        )
        dv = v_set - v
        set_thw = self._min_gap / v + self._min_timegap
        dthw = casadi.if_else(is_without_lead, 0.0, set_thw - dhw / v)

        weights = self._weights
        cost = (
            weights.cte * cte**2
            + weights.dtheta * dtheta**2
            + weights.dv * casadi.if_else(is_without_lead, dv**2, 0.0)
            + weights.dthw * dthw**2
        )

        errors = {"cte": cte, "dtheta": dtheta, "dv": dv, "dthw": dthw, "cost": cost}
        for name, expression in errors.items():
            model.set_expression(name, expression)

        model.setup()

        return model

    def _create_mpc(self) -> do_mpc.controller.MPC:
        mpc = do_mpc.controller.MPC(self._model)

        solver_options = {
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "print_time": 0,
        }
        if self._use_ma27:
            solver_options["ipopt.linear_solver"] = "MA27"

        mpc.set_param(
            n_horizon=self.N_HORIZON,
            t_step=self._dt,
            n_robust=1,
            store_full_solution=True,
            nlpsol_opts=solver_options,
        )

        mpc.set_objective(lterm=self._model.aux["cost"], mterm=casadi.DM(0))
        mpc.set_rterm(delta_v=self.STEERING_RATE_PENALTY, a=self.ACCELERATION_PENALTY)

        mpc.bounds["lower", "_x", "delta"] = -self.MAX_STEERING_ANGLE
        mpc.bounds["upper", "_x", "delta"] = self.MAX_STEERING_ANGLE
        mpc.bounds["lower", "_x", "v"] = 0.0
        mpc.bounds["upper", "_x", "v"] = self.MAX_V
        mpc.bounds["lower", "_u", "delta_v"] = -self.MAX_STEERING_RATE
        mpc.bounds["upper", "_u", "delta_v"] = self.MAX_STEERING_RATE
        mpc.bounds["lower", "_u", "a"] = -self.MAX_A
        mpc.bounds["upper", "_u", "a"] = self.MAX_A

        tvp_template = mpc.get_tvp_template()

        def get_reference(
            t_now: float,  # noqa: ARG001
        ) -> castools.structure.SXStruct | castools.structure.MXStruct:
            for name, values in self._reference.items():
                for k, value in enumerate(values):
                    tvp_template["_tvp", k, name] = value
            return tvp_template

        mpc.set_tvp_fun(get_reference)
        mpc.setup()

        return mpc
