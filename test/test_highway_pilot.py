from pathlib import Path

import pytest

from simple_simulation.pilots import HighwayPilot
from simple_simulation.simulation_core import SimulationCore

DATA_DIR = Path(__file__).parent / "test_data"
DT = 0.1


@pytest.fixture(scope="module")
def first_observation() -> dict:
    return SimulationCore(DATA_DIR / "challenger_a" / "a2.json").reset()


def observe(first_observation: dict, ego_v: float, **leads: tuple[float, float]):
    """Replace the object vehicles by leads, given as distance to the ego and speed."""
    ego = first_observation["dynamic_objects"]["ego"]
    vehicles = {
        name: ego | {"x": ego["x"] + distance, "v": v}
        for name, (distance, v) in leads.items()
    }
    return first_observation | {
        "dynamic_objects": {"ego": ego | {"v": ego_v}, **vehicles}
    }


def test_new_lead_does_not_trigger_emergency_braking(first_observation: dict):
    pilot = HighwayPilot(DT)

    pilot.step(observe(first_observation, 30.0, first=(90.0, 27.0)))
    pilot.step(observe(first_observation, 30.0, second=(90.0, 20.0)))

    assert not pilot.monitoring["aeb_active"].any()


def test_braking_lead_triggers_emergency_braking(first_observation: dict):
    pilot = HighwayPilot(DT)

    pilot.step(observe(first_observation, 30.0, lead=(30.0, 21.0)))
    _, a = pilot.step(observe(first_observation, 30.0, lead=(29.0, 20.0)))

    assert pilot.monitoring["aeb_active"][-1]
    assert a <= -4


def test_lane_changes_are_five_seconds_apart(first_observation: dict):
    pilot = HighwayPilot(DT)
    pilot._time_since_LC = 0.0  # noqa: SLF001

    for _ in range(10):
        pilot.step(observe(first_observation, 33.0))

    assert pilot._time_since_LC == pytest.approx(1.0)  # noqa: SLF001
