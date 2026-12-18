import numpy as np
import pytest
from commonroad.common.solution import VehicleType

from simple_simulation.pilots.acc import LongitudinalTarget
from simple_simulation.pilots.lane_keeping import ReferencePath
from simple_simulation.pilots.mpc_controller import CostWeights, MpcController
from simple_simulation.traffic_situation import Neighbour
from simple_simulation.vehicle import VehicleParameters, VehicleState

DT = 0.1
N = MpcController.N_HORIZON
VEHICLE = VehicleParameters(
    dynamics_type=VehicleType.BMW_320i,
    length=4.5,
    width=1.6,
    front_axle=1.2,
    rear_axle=1.4,
)

EGO = VehicleState(x=0.0, y=0.0, delta=0.0, v=20.0, theta=0.02, length=4.5, width=1.6)
# 1 m left of the ego
PATH = ReferencePath(
    points=np.column_stack((2.0 * np.arange(1, N + 1), np.ones(N))),
    headings=np.zeros(N),
)
FREE = LongitudinalTarget(velocity=25.0, lead=None)
BEHIND_LEAD = LongitudinalTarget(velocity=25.0, lead=Neighbour(1, 30.0, 15.0))


def control(
    target: LongitudinalTarget, weights: CostWeights | None = None
) -> tuple[MpcController, tuple[float, float]]:
    controller = MpcController(
        DT, VEHICLE, min_timegap=1.6, min_gap=3.0, weights=weights
    )
    return controller, controller.make_step(EGO, PATH, target)


def test_steers_to_the_path_and_accelerates_to_the_velocity():
    _, (delta_v, a) = control(FREE)

    assert delta_v > 0
    assert a > 0


def test_brakes_behind_a_close_lead():
    _, (_, a) = control(
        LongitudinalTarget(velocity=25.0, lead=Neighbour(1, 15.0, 15.0))
    )

    assert a < 0


@pytest.mark.parametrize(
    ("target", "dthw", "cost"),
    [
        (FREE, 0.0, 1.0**2 + 0.02**2 + 5.0**2),
        # 3 m / 20 m/s + 1.6 s - 30 m / 20 m/s, the velocity does not count
        (BEHIND_LEAD, 0.25, 1.0**2 + 0.02**2 + 10 * 0.25**2),
    ],
    ids=["free", "behind_lead"],
)
def test_errors_of_the_current_state(
    target: LongitudinalTarget, dthw: float, cost: float
):
    controller, _ = control(target)

    errors = {name: values[0] for name, values in controller.errors.items()}

    assert errors == pytest.approx(
        {"cte": 1.0, "dtheta": 0.02, "dv": 5.0, "dthw": dthw, "cost": cost}, abs=1e-6
    )


@pytest.mark.parametrize("target", [FREE, BEHIND_LEAD], ids=["free", "behind_lead"])
def test_solver_minimizes_the_cost(target: LongitudinalTarget):
    controller, _ = control(target)

    mpc = controller._mpc  # noqa: SLF001
    penalty = sum(
        weight
        * np.sum(np.diff(mpc.data.prediction(("_u", name)).reshape(-1), prepend=0) ** 2)
        for name, weight in (
            ("delta_v", MpcController.STEERING_RATE_PENALTY),
            ("a", MpcController.ACCELERATION_PENALTY),
        )
    )
    objective = mpc.solver_stats["iterations"]["obj"][-1]
    assert controller.errors["cost"].sum() + penalty == pytest.approx(
        objective, rel=1e-4
    )


@pytest.mark.parametrize(
    ("weights", "target"),
    [
        (CostWeights(cte=0.0), FREE),
        # The steering rate is at its limit otherwise
        (CostWeights(dtheta=1000.0), FREE),
        (CostWeights(dv=0.0), FREE),
        (CostWeights(dthw=0.0), BEHIND_LEAD),
    ],
    ids=["cte", "dtheta", "dv", "dthw"],
)
def test_every_weight_counts(weights: CostWeights, target: LongitudinalTarget):
    _, default = control(target)
    _, changed = control(target, weights)

    assert changed != pytest.approx(default, rel=1e-2)
