import json
import math
from pathlib import Path

import pytest
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.trajectory import Trajectory
from simple_scenario import Scenario

from simple_simulation import simulate
from simple_simulation.configuration import DRIVEN_MODELS, Configuration
from simple_simulation.simulation_core import SimulationCore
from simple_simulation.vehicle import EGO_ID

A2 = Path(__file__).parent / "test_data" / "challenger_a" / "a2.json"

DIMENSIONS = {"small": (4.298, 1.674), "medium": (4.508, 1.61), "van": (4.569, 1.844)}


def scenario(ego: dict, lead: dict) -> dict:
    """The lead starts 50 m ahead of the ego."""
    config = json.loads(A2.read_text())
    config["ego_configuration"] |= ego
    config["vehicles"][0] |= lead
    return config


@pytest.mark.parametrize("ego_type", DIMENSIONS)
@pytest.mark.parametrize("lead_type", DIMENSIONS)
def test_dimensions_of_the_vehicle_types(ego_type: str, lead_type: str):
    core = SimulationCore(
        scenario({"vehicle_type_name": ego_type}, {"vehicle_type_name": lead_type})
    )

    ego, lead = core.scene.vehicles[EGO_ID], core.scene.vehicles[0]

    assert (ego.length, ego.width) == DIMENSIONS[ego_type]
    assert (lead.length, lead.width) == DIMENSIONS[lead_type]
    assert core.metrics["dhw"] == pytest.approx(50 - (ego.length + lead.length) / 2)


def test_custom_dimensions():
    truck = {"vehicle_type_name": "custom", "length": 16.0, "width": 2.5}
    limits = {"v_lon_max": 25.0, "a_lon_min": -6.0, "a_lon_max": 2.0}
    config = scenario(truck | limits, truck)

    core = SimulationCore(config)

    assert core.scene.vehicles[EGO_ID].length == 16.0
    assert core.scene.vehicles[0].width == 2.5
    assert core.metrics["dhw"] == pytest.approx(50 - 16)
    assert simulate(config).termination_reason == "collision"


@pytest.mark.parametrize("vehicle_type", DIMENSIONS)
def test_every_vehicle_type_can_be_driven(vehicle_type: str):
    config = scenario({"vehicle_type_name": vehicle_type}, {})
    config["vehicles"] = []

    assert simulate(config).termination_reason == "goal_reached"


@pytest.mark.parametrize("vehicle_type", DIMENSIONS)
@pytest.mark.parametrize("dynamics_model", DRIVEN_MODELS)
def test_every_dynamics_model_steers_and_brakes(dynamics_model: str, vehicle_type: str):
    core = SimulationCore(
        scenario({"vehicle_type_name": vehicle_type}, {}),
        Configuration.load({"ego": {"dynamics_model": dynamics_model}}),
    )
    start = core.scene.vehicles[EGO_ID]

    for _ in range(5):
        core.step({EGO_ID: (0.02, -2.0)})

    ego = core.scene.vehicles[EGO_ID]
    assert ego.v == pytest.approx(start.v - 1.0, abs=0.2)
    assert ego.x == pytest.approx(start.x + 13.6, abs=0.2)
    assert ego.y > start.y
    assert ego.theta > 0


@pytest.mark.parametrize("dynamics_model", DRIVEN_MODELS)
def test_every_dynamics_model_changes_the_lane(dynamics_model: str):
    result = simulate(
        A2.with_name("a4.json"), {"ego": {"dynamics_model": dynamics_model}}
    )

    assert result.termination_reason == "goal_reached"
    ys = [state.y for state in result.ego_states]
    assert max(ys) == pytest.approx(-1.875, abs=0.25)  # Center of the left lane


@pytest.mark.parametrize("dynamics_model", DRIVEN_MODELS)
def test_vehicle_turns_around_its_rear_axle(dynamics_model: str):
    core = SimulationCore(
        scenario({"v0": 3.0}, {}),
        Configuration.load({"ego": {"dynamics_model": dynamics_model}}),
    )
    parameters = core.vehicle_parameters[EGO_ID]
    start = core.scene.vehicles[EGO_ID]

    for _ in range(20):
        core.step({EGO_ID: (0.1, 0.0)})

    # Slowly, the rear wheels roll without slip. Thus the center moves to the left of
    # its heading.
    before = core.scene.vehicles[EGO_ID]
    core.step({EGO_ID: (0.0, 0.0)})
    after = core.scene.vehicles[EGO_ID]
    direction = math.atan2(after.y - before.y, after.x - before.x)
    heading = (before.theta + after.theta) / 2
    slip_angle = math.atan(
        math.tan(after.delta) * parameters.rear_axle / parameters.wheelbase
    )
    assert start.theta == 0
    assert direction - heading == pytest.approx(slip_angle, abs=0.02)


@pytest.mark.parametrize(
    ("first", "last", "message"), [(3, 200, "appears"), (0, 10, "ends"), (0, 0, "ends")]
)
def test_vehicle_without_a_complete_trajectory(
    monkeypatch: pytest.MonkeyPatch, first: int, last: int, message: str
):
    scenario = Scenario.from_x(A2)
    cr_interface = scenario.get_cr_interface()
    (obstacle,) = cr_interface.scenario.dynamic_obstacles
    obstacle.initial_state.time_step = first
    states = obstacle.prediction.trajectory.state_list[:last]
    obstacle.prediction = (
        TrajectoryPrediction(Trajectory(1, states), obstacle.obstacle_shape)
        if states
        else None
    )
    monkeypatch.setattr(scenario, "get_cr_interface", lambda: cr_interface)
    monkeypatch.setattr(Scenario, "from_x", lambda _: scenario)

    with pytest.raises(ValueError, match=message):
        simulate(scenario)
