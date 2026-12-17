import json
from pathlib import Path

import pytest

from simple_simulation import simulate
from simple_simulation.simulation_core import SimulationCore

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

    ego, lead = core.scene.vehicles["ego"], core.scene.vehicles[0]

    assert (ego.length, ego.width) == DIMENSIONS[ego_type]
    assert (lead.length, lead.width) == DIMENSIONS[lead_type]
    assert core.metrics["dhw"] == pytest.approx(50 - (ego.length + lead.length) / 2)


def test_custom_dimensions():
    truck = {"vehicle_type_name": "custom", "length": 16.0, "width": 2.5}
    limits = {"v_lon_max": 25.0, "a_lon_min": -6.0, "a_lon_max": 2.0}
    config = scenario(truck | limits, truck)

    core = SimulationCore(config)

    assert core.scene.vehicles["ego"].length == 16.0
    assert core.scene.vehicles[0].width == 2.5
    assert core.metrics["dhw"] == pytest.approx(50 - 16)
    assert simulate(config).termination_reason == "collision"


@pytest.mark.parametrize("vehicle_type", DIMENSIONS)
def test_every_vehicle_type_can_be_driven(vehicle_type: str):
    config = scenario({"vehicle_type_name": vehicle_type}, {})
    config["vehicles"] = []

    assert simulate(config).termination_reason == "goal_reached"
