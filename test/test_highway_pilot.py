from pathlib import Path

import pytest

from simple_simulation.pilots import HighwayPilot
from simple_simulation.simulation_core import SimulationCore
from simple_simulation.vehicle import EGO_ID

DATA_DIR = Path(__file__).parent / "test_data"


@pytest.fixture(scope="module")
def core() -> SimulationCore:
    return SimulationCore(DATA_DIR / "challenger_a" / "a2.json")


@pytest.fixture(scope="module")
def first_observation(core: SimulationCore) -> dict:
    return core.reset()


@pytest.fixture
def pilot(core: SimulationCore) -> HighwayPilot:
    return HighwayPilot(core.dt, core.vehicle_parameters[EGO_ID], EGO_ID)


def observe(first_observation: dict, ego_v: float, **leads: tuple[float, float]):
    """Replace the object vehicles by leads, given as distance to the ego and speed."""
    ego = first_observation["dynamic_objects"][EGO_ID]
    vehicles = {
        name: ego | {"x": ego["x"] + distance, "v": v}
        for name, (distance, v) in leads.items()
    }
    return first_observation | {
        "dynamic_objects": {EGO_ID: ego | {"v": ego_v}, **vehicles}
    }


def test_new_lead_does_not_trigger_emergency_braking(
    pilot: HighwayPilot, first_observation: dict
):
    pilot.step(observe(first_observation, 30.0, first=(90.0, 27.0)))
    pilot.step(observe(first_observation, 30.0, second=(90.0, 20.0)))

    assert not pilot.monitoring["aeb_active"].any()


def test_braking_lead_triggers_emergency_braking(
    pilot: HighwayPilot, first_observation: dict
):
    pilot.step(observe(first_observation, 30.0, lead=(30.0, 21.0)))
    _, a = pilot.step(observe(first_observation, 30.0, lead=(29.0, 20.0)))

    assert pilot.monitoring["aeb_active"][-1]
    assert a <= -4
