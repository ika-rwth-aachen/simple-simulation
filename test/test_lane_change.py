from pathlib import Path

import numpy as np
import pytest
from simple_scenario import LaneletNetworkWrapper, Scenario

from simple_simulation.pilots.acc import LongitudinalTarget
from simple_simulation.pilots.lane_change import LaneChangeAssist
from simple_simulation.pilots.lane_keeping import follow_lane
from simple_simulation.traffic_situation import Neighbour, TrafficSituation
from simple_simulation.vehicle import VehicleState

DATA_DIR = Path(__file__).parent / "test_data"
DT = 0.1
N_STEPS = 15

# Straight road along the x axis
RIGHT, LEFT = 1000, 1001
LANE_Y = {RIGHT: -5.625, LEFT: -1.875}

SLOW_LEAD = Neighbour(1, 40.0, 18.0)


@pytest.fixture(scope="module")
def road() -> LaneletNetworkWrapper:
    scenario = Scenario.from_x(DATA_DIR / "challenger_a" / "a2.json")
    return scenario.get_cr_interface().lanelet_network_wrapper


class Ego:
    """Drives exactly on the path of the lane change."""

    def __init__(
        self, road: LaneletNetworkWrapper, lanelet_id: int, v: float = 20.0
    ) -> None:
        self._road = road
        self._assist = LaneChangeAssist(DT, N_STEPS)
        self.x, self.y, self.v = 50.0, LANE_Y[lanelet_id], v

    def step(
        self,
        velocity: float = 30.0,
        lead: Neighbour | None = None,
        is_allowed: bool = True,
        **neighbours: Neighbour,
    ) -> bool:
        """Return whether the ego is changing the lane."""
        path = self._assist.update(
            self._road,
            VehicleState(
                self.x, self.y, delta=0.0, v=self.v, theta=0.0, length=4.5, width=1.8
            ),
            TrafficSituation(
                ego_v=self.v,
                lanelet_id=self._road.find_lanelet_id_by_position(self.x, self.y),
                lead=lead,
                **neighbours,
            ),
            LongitudinalTarget(velocity, lead),
            is_allowed,
        )
        if path is None:
            self.x += self.v * DT
            return False

        assert path.points.shape == (N_STEPS, 2)
        assert path.headings.shape == (N_STEPS,)
        self.x, self.y = path.points[1]
        return True


def test_passes_a_slow_lead_on_the_left(road: LaneletNetworkWrapper):
    ego = Ego(road, RIGHT)

    n_steps = 0
    while ego.step(lead=SLOW_LEAD):
        n_steps += 1

    assert ego.y == pytest.approx(LANE_Y[LEFT], abs=0.01)
    assert n_steps * DT == pytest.approx(LaneChangeAssist.DURATION, abs=2 * DT)


def test_goes_back_to_the_right(road: LaneletNetworkWrapper):
    ego = Ego(road, LEFT, v=30.0)

    while ego.step():
        pass

    assert ego.y == pytest.approx(LANE_Y[RIGHT], abs=0.01)


@pytest.mark.parametrize(
    "case",
    [
        {"velocity": 30.0},  # Nobody is in the way
        {"velocity": 22.0, "lead": SLOW_LEAD},  # Almost as fast as wanted
        {"velocity": 30.0, "lead": Neighbour(1, 90.0, 18.0)},  # Far away
    ],
)
def test_stays_without_a_reason(road: LaneletNetworkWrapper, case: dict):
    assert not Ego(road, RIGHT).step(**case)


def test_stays_at_low_velocities(road: LaneletNetworkWrapper):
    assert not Ego(road, RIGHT, v=16.0).step(lead=SLOW_LEAD)


def test_does_not_undertake(road: LaneletNetworkWrapper):
    assert not Ego(road, LEFT, v=30.0).step(lead=Neighbour(1, 60.0, 28.0))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    ("position", "gap", "v", "is_free"),
    [
        ("lead", 9.0, 40.0, False),  # Too close
        ("lead", 40.0, 40.0, False),  # THW below 3 s and gap below 70 m
        ("lead", 71.0, 40.0, True),
        ("rear", 9.0, 10.0, False),  # Too close
        ("rear", 30.0, 40.0, False),  # THW below 1 s
        ("rear", 45.0, 44.0, False),  # Would have to brake
        ("rear", 45.0, 20.0, True),
    ],
)
def test_needs_a_free_lane(
    road: LaneletNetworkWrapper,
    side: str,
    position: str,
    gap: float,
    v: float,
    is_free: bool,
):
    neighbour = {f"{side}_{position}": Neighbour(2, gap, v)}

    if side == "left":
        is_changing = Ego(road, RIGHT, v=25.0).step(lead=SLOW_LEAD, **neighbour)
    else:
        is_changing = Ego(road, LEFT, v=25.0).step(velocity=25.0, **neighbour)

    assert is_changing == is_free


def test_emergency_braking_aborts_a_lane_change(road: LaneletNetworkWrapper):
    ego = Ego(road, RIGHT)
    assert ego.step(lead=SLOW_LEAD)

    assert not ego.step(lead=SLOW_LEAD, is_allowed=False)


def test_waits_between_lane_changes(road: LaneletNetworkWrapper):
    ego = Ego(road, RIGHT, v=20.0)
    while ego.step(lead=SLOW_LEAD):
        pass

    n_steps = 1
    while not ego.step(velocity=20.0):
        n_steps += 1

    assert n_steps * DT == pytest.approx(LaneChangeAssist.WAITING_TIME, abs=3 * DT)


def test_path_is_smooth(road: LaneletNetworkWrapper):
    ego = Ego(road, RIGHT)

    ys = [ego.y]
    while ego.step(lead=SLOW_LEAD):
        ys.append(ego.y)

    lateral_velocity = np.diff(ys) / DT
    assert (lateral_velocity >= 0).all()
    # 15/8 of the mean velocity is the maximum of the polynomial
    assert lateral_velocity.max() == pytest.approx(15 / 8 * 3.75 / 4, abs=0.1)


def test_needs_enough_road(road: LaneletNetworkWrapper):
    ego = Ego(road, RIGHT)  # Needs 80 m

    ego.x = 925.0
    assert not ego.step(lead=SLOW_LEAD)
    ego.x = 915.0
    assert ego.step(lead=SLOW_LEAD)


def test_lane_keeping_ends_with_the_lane(road: LaneletNetworkWrapper):
    path = follow_lane(road, RIGHT, start_s=980.0, step_length=3.0, n_steps=N_STEPS)

    assert path.points[0] == pytest.approx([983.0, LANE_Y[RIGHT]], abs=0.01)
    assert path.points[-1] == pytest.approx([1000.0, LANE_Y[RIGHT]], abs=0.01)
    assert path.headings == pytest.approx(np.zeros(N_STEPS))
