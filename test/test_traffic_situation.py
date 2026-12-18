import math
from pathlib import Path

import pytest
from simple_scenario import LaneletNetworkWrapper, Scenario

from simple_simulation.observation import Observation
from simple_simulation.traffic_situation import (
    Neighbour,
    TrafficSituation,
    required_deceleration,
    time_headway,
)
from simple_simulation.vehicle import EGO_ID, VehicleId, VehicleState

SCENARIO = Path(__file__).parent / "test_data" / "challenger_a" / "a2.json"
RIGHT_LANE, LEFT_LANE = -5.625, -1.875


@pytest.fixture(scope="module")
def road() -> LaneletNetworkWrapper:
    return Scenario.from_x(SCENARIO).get_cr_interface().lanelet_network_wrapper


def vehicle(
    x: float, y: float = RIGHT_LANE, v: float = 20.0, length: float = 4.0
) -> VehicleState:
    return VehicleState(x, y, delta=0.0, v=v, theta=0.0, length=length, width=2.0)


def observe(road: LaneletNetworkWrapper, ego: VehicleState, *others: VehicleState):
    """The object vehicles get the ids 1, 2, ... in their order."""
    vehicles: dict[VehicleId, VehicleState] = {EGO_ID: ego}
    vehicles |= dict(enumerate(others, start=1))
    return Observation(dt=0.1, road=road, vehicles=vehicles)


def test_neighbours_and_gaps(road: LaneletNetworkWrapper):
    observation = observe(
        road,
        vehicle(100, RIGHT_LANE),
        vehicle(150, RIGHT_LANE, length=10.0),  # 1: ahead
        vehicle(200, RIGHT_LANE),  # 2: far ahead
        vehicle(120, LEFT_LANE),  # 3: left ahead
        vehicle(80, LEFT_LANE, v=30.0),  # 4: left behind
    )

    situation = TrafficSituation.perceive(observation, EGO_ID)

    assert situation.lead == Neighbour(1, pytest.approx(43), 20.0)
    assert situation.left_lead == Neighbour(3, pytest.approx(16), 20.0)
    assert situation.left_rear == Neighbour(4, pytest.approx(16), 30.0)
    assert situation.right_lead is None
    assert situation.right_rear is None


def test_both_sides_are_measured_alike(road: LaneletNetworkWrapper):
    observation = observe(
        road,
        vehicle(100, LEFT_LANE),
        vehicle(120, RIGHT_LANE),
        vehicle(80, RIGHT_LANE),
    )

    situation = TrafficSituation.perceive(observation, EGO_ID)

    assert situation.right_lead.gap == pytest.approx(16)
    assert situation.right_rear.gap == pytest.approx(16)


def test_observation_is_not_changed(road: LaneletNetworkWrapper):
    observation = observe(road, vehicle(100), vehicle(150))
    before = dict(observation.vehicles)

    TrafficSituation.perceive(observation, EGO_ID)

    assert observation.vehicles == before


def test_headways(road: LaneletNetworkWrapper):
    observation = observe(road, vehicle(100, v=20.0), vehicle(144, v=10.0))

    situation = TrafficSituation.perceive(observation, EGO_ID)

    assert situation.dhw == pytest.approx(40)
    assert situation.thw == pytest.approx(2)
    assert situation.ttc == pytest.approx(4)


def test_headways_without_lead(road: LaneletNetworkWrapper):
    situation = TrafficSituation.perceive(observe(road, vehicle(100)), EGO_ID)

    assert situation.dhw == situation.thw == situation.ttc == math.inf


def test_headways_in_a_collision(road: LaneletNetworkWrapper):
    observation = observe(road, vehicle(100, v=20.0), vehicle(103, v=10.0))

    situation = TrafficSituation.perceive(observation, EGO_ID)

    assert situation.dhw == situation.thw == situation.ttc == 0


def test_lead_acceleration_needs_the_same_lead(road: LaneletNetworkWrapper):
    def perceive(lead_id: int, v: float, previous: TrafficSituation | None = None):
        vehicles = {EGO_ID: vehicle(100), lead_id: vehicle(150, v=v)}
        observation = Observation(dt=0.1, road=road, vehicles=vehicles)
        return TrafficSituation.perceive(observation, EGO_ID, previous)

    first = perceive(1, 20.0)

    assert first.lead_a == 0
    assert perceive(1, 19.5, previous=first).lead_a == pytest.approx(-5)
    assert perceive(2, 19.5, previous=first).lead_a == 0


@pytest.mark.parametrize(
    ("gap", "rear_v", "lead_v", "lead_a", "deceleration", "ttc"),
    [
        (60, 30, 20, 0, -10 / 6, 6),
        (60, 20, 30, 0, 0, math.inf),
        # The lead brakes: both have the same position after 4 s
        (40, 20, 20, -5, -5, 4),
        # Braking up to 1 m/s^2 is ignored
        (40, 20, 20, -1, 0, math.inf),
    ],
)
def test_required_deceleration(
    gap: float,
    rear_v: float,
    lead_v: float,
    lead_a: float,
    deceleration: float,
    ttc: float,
):
    actual = required_deceleration(gap, rear_v, lead_v, lead_a)

    assert actual == pytest.approx((deceleration, ttc))


@pytest.mark.parametrize("lead_v", [10.0, 20.0, 30.0])
@pytest.mark.parametrize("gap", [0.0, -1.0])
def test_no_deceleration_is_enough_in_a_collision(gap: float, lead_v: float):
    assert required_deceleration(gap, 20.0, lead_v) == (-math.inf, 0.0)


def test_time_headway_of_a_standing_vehicle():
    assert time_headway(10, 0) == math.inf
    assert time_headway(0, 0) == 0
