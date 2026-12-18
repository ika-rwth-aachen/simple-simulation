from dataclasses import replace
from pathlib import Path

import pytest

from simple_simulation.observation import Observation
from simple_simulation.pilots import HighwayPilot
from simple_simulation.simulation_core import SimulationCore
from simple_simulation.vehicle import EGO_ID

DATA_DIR = Path(__file__).parent / "test_data"


@pytest.fixture(scope="module")
def core() -> SimulationCore:
    return SimulationCore(DATA_DIR / "challenger_a" / "a2.json")


@pytest.fixture(scope="module")
def first_observation(core: SimulationCore) -> Observation:
    return core.observation


@pytest.fixture
def pilot(core: SimulationCore) -> HighwayPilot:
    return HighwayPilot(core.dt, core.vehicle_parameters[EGO_ID], EGO_ID)


def observe(
    first_observation: Observation, ego_v: float, leads: dict[int, tuple[float, float]]
) -> Observation:
    """
    Replace the object vehicles by leads, given by their ids as distance to the ego
    and speed.
    """
    ego = first_observation.vehicles[EGO_ID]
    vehicles = {
        vehicle_id: replace(ego, x=ego.x + distance, v=v)
        for vehicle_id, (distance, v) in leads.items()
    }
    return replace(
        first_observation, vehicles={EGO_ID: replace(ego, v=ego_v)} | vehicles
    )


def test_new_lead_does_not_trigger_emergency_braking(
    pilot: HighwayPilot, first_observation: Observation
):
    pilot.step(observe(first_observation, 30.0, {1: (90.0, 27.0)}))
    pilot.step(observe(first_observation, 30.0, {2: (90.0, 20.0)}))

    assert not pilot.monitoring["aeb_active"].any()


def test_braking_lead_triggers_emergency_braking(
    pilot: HighwayPilot, first_observation: Observation
):
    pilot.step(observe(first_observation, 30.0, {1: (30.0, 21.0)}))
    _, a = pilot.step(observe(first_observation, 30.0, {1: (29.0, 20.0)}))

    assert pilot.monitoring["aeb_active"][-1]
    assert a <= -4
