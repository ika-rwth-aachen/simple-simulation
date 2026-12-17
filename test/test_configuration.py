import json
from pathlib import Path

import pytest

from simple_simulation.configuration import Actor, Configuration, TerminationCriteria
from simple_simulation.simulation_core import SimulationCore
from simple_simulation.simulation_manager import SingleSimulationManager

DATA_DIR = Path(__file__).parent / "test_data"

REPLAYED = Actor("traj", None)


def test_defaults():
    actors = Configuration.load(None).actors([0, 1])

    assert actors == {"ego": Actor("ks", "highway_pilot"), 0: REPLAYED, 1: REPLAYED}


def test_file_and_dict_are_equivalent(tmp_path: Path):
    source = {"termination_criteria": {"collision": False}}
    file = tmp_path / "config.json"
    file.write_text(json.dumps(source))

    configuration = Configuration.load(file)

    assert configuration == Configuration.load(source)
    assert configuration.termination_criteria == TerminationCriteria(collision=False)


def test_specific_object_falls_back_to_the_object_defaults():
    configuration = Configuration.load(
        {
            "objects": {
                "default_pilot": "dummy_pilot",
                "default_dynamics_model": "ks",
                "specific_objects": {
                    "1": {"pilot": "highway_pilot"},
                    "2": {"dynamics_model": "traj"},
                },
            }
        }
    )

    actors = configuration.actors([0, 1, 2])

    assert actors[0] == Actor("ks", "dummy_pilot")
    assert actors[1] == Actor("ks", "highway_pilot")
    assert actors[2] == REPLAYED


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ({"egoo": {}}, "egoo"),
        ({"termination_criteria": {"max_duration": 10}}, "max_duration"),
        ({"ego": {"pilot": "unknown"}}, "pilot of 'ego'"),
        ({"ego": {"dynamics_model": "cr"}}, "dynamics model of 'ego'"),
        ({"ego": {"dynamics_model": "traj"}}, "ego cannot follow"),
        ({"objects": {"default_pilot": "unknown"}}, "pilot of 'objects'"),
        (
            {"objects": {"specific_objects": {"1": {"pilot": "highway_pilot"}}}},
            "cannot have a pilot",
        ),
    ],
)
def test_invalid_configuration(source: dict, message: str):
    with pytest.raises(ValueError, match=message):
        Configuration.load(source)


def test_unknown_vehicle_id():
    configuration = Configuration.load(
        {"objects": {"specific_objects": {"1104": {"dynamics_model": "ks"}}}}
    )

    with pytest.raises(ValueError, match="1104"):
        configuration.actors([0, 1, 2])


def test_configuration_reaches_the_simulation():
    scenario = DATA_DIR / "challenger_a" / "a2.json"
    config = {"termination_criteria": {"collision": False}}

    assert _termination_reason(scenario) == "is_collision"
    assert _termination_reason(scenario, config) != "is_collision"
    # Runs in the same process do not influence each other
    assert _termination_reason(scenario) == "is_collision"


def test_core_expects_actions_for_driven_vehicles_only():
    core = SimulationCore(DATA_DIR / "challenger_a" / "a2.json", silent=True)
    core.reset()

    with pytest.raises(ValueError, match="Expected actions"):
        core.step({})
    with pytest.raises(ValueError, match="Expected actions"):
        core.step({"ego": (0.0, 0.0), 0: (0.0, 0.0)})


def _termination_reason(scenario: Path, config: dict | None = None) -> str:
    return SingleSimulationManager(scenario, config).simulate()["termination_reason"]
