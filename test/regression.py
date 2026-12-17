"""
Reference runs that pin down the driving behaviour step by step.

Run `python -m test.regression` from the repository root to write the references anew.
Only do this in a commit that is meant to change the behaviour.
"""

import json
from pathlib import Path

from simple_simulation.simulation_manager import SingleSimulationManager

DATA_DIR = Path(__file__).parent / "test_data"
REFERENCE_DIR = DATA_DIR / "regression"

STATE_KEYS = ("x", "y", "delta", "v", "theta")

# Name -> scenario and configuration
CASES = {
    name: (DATA_DIR / "challenger_a" / f"{name}.json", None)
    for name in ("a0", "a1", "a2", "a3", "a4", "a5", "standstill")
} | {
    "highway": (
        DATA_DIR / "simulation_config" / "highway.json",
        {
            "termination_criteria": {"collision": False, "off_road": False},
            "objects": {"specific_objects": {"1": {"dynamics_model": "ks"}}},
        },
    )
}


def run_case(name: str) -> dict:
    scenario, config = CASES[name]
    result = SingleSimulationManager(scenario, config).simulate()

    return {
        "termination_reason": result["termination_reason"],
        "termination_time_step": result["termination_time_step"],
        "dhw_min": float(result["dhw_min"]),
        "ego": [
            [float(state[key]) for key in STATE_KEYS]
            + [float(value) for value in state["action"]]
            for state in result["ego_states"]
        ],
    }


def reference_file(name: str) -> Path:
    return REFERENCE_DIR / f"{name}.json"


def write_references() -> None:
    for name in CASES:
        reference = run_case(name)
        reference["ego"] = [
            [round(value, 8) for value in row] for row in reference["ego"]
        ]
        rows = ",\n".join(json.dumps(row) for row in reference.pop("ego"))
        head = json.dumps(reference, indent=2)[:-2]
        reference_file(name).write_text(f'{head},\n  "ego": [\n{rows}\n]\n}}\n')


if __name__ == "__main__":
    write_references()
