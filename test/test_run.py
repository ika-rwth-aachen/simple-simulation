import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
from simple_scenario import Scenario

from simple_simulation import VideoFile, simulate, simulate_batch
from simple_simulation.observation import Observation
from simple_simulation.pilots import PILOTS, DummyPilot
from simple_simulation.vehicle import EGO_ID

DATA_DIR = Path(__file__).parent / "test_data"
A1 = DATA_DIR / "challenger_a" / "a1.json"
A2 = DATA_DIR / "challenger_a" / "a2.json"
XML = DATA_DIR / "ZAM_ValidationScenario+No+00001-0_0_T-0.xml"


@pytest.mark.parametrize(
    "scenario",
    [A2, str(A2), json.loads(A2.read_text()), Scenario.from_x(A2)],
    ids=["path", "str", "config", "object"],
)
def test_scenario_sources(scenario: str | Path | dict | Scenario):
    result = simulate(scenario)

    assert result.scenario_name == "a2"
    assert result.termination_reason == "collision"
    assert result.collision_vehicle_id == 0


def test_distance_is_zero_in_a_collision():
    result = simulate(A2)

    assert result.termination_reason == "collision"
    assert result.dhw_min == result.thw_min == result.ttc_min == 0


def test_commonroad_file():
    result = simulate(XML)

    assert result.termination_reason is not None


@pytest.fixture
def short_road() -> dict:
    """The road ends 10 m after the goal."""
    scenario = json.loads(A2.read_text())
    scenario["road"]["segments"][0]["length"] = 460
    scenario["vehicles"] = []
    return scenario


def test_goal_close_to_the_end_of_the_road(short_road: dict):
    assert simulate(short_road).termination_reason == "goal_reached"


def test_end_of_the_road(short_road: dict):
    result = simulate(short_road, {"termination_criteria": {"goal_reached": False}})

    assert result.termination_reason == "off_road"
    assert result.ego_states[-1].x == pytest.approx(460, abs=4)


def test_start_off_road():
    scenario = json.loads(A2.read_text())
    scenario["ego_configuration"]["start_t"] = 20

    result = simulate(scenario)

    assert result.termination_reason == "off_road"
    assert result.termination_time_step == 0
    assert result.ego_states == []


def test_ego_states():
    result = simulate(A2)

    assert len(result.ego_states) == result.termination_time_step
    assert result.ego_states[0].x == 50
    assert len(result.ego_states[0].action) == 2


def test_save(tmp_path: Path):
    result = simulate(A2)

    file = result.save(tmp_path / "results")

    content = json.loads(file.read_text())
    assert file.name == "a2.json"
    assert content["termination_reason"] == "collision"
    assert content["termination_time_step"] == result.termination_time_step
    assert content["dhw_min"] == result.dhw_min
    assert len(content["ego_states"]) == len(result.ego_states)
    # One object per time step, keyed by the attributes of the ego state
    state = result.ego_states[0]
    assert content["ego_states"][0] == asdict(state) | {"action": list(state.action)}


def test_plot(tmp_path: Path):
    simulate(A2).plot(tmp_path)

    assert {file.name for file in tmp_path.iterdir()} == {
        "ego_a2_ref_line.png",
        "ego_a2_thw.png",
        "ego_a2_cross_track_error.png",
        "ego_a2_heading.png",
    }


class CountingPilot(DummyPilot):
    """Records other values than the highway_pilot and has no plots."""

    def __init__(self, *args):
        super().__init__(*args)
        self._n_steps = 0

    @property
    def monitoring(self) -> dict[str, np.ndarray]:
        return {"step": np.arange(self._n_steps)}

    def step(self, observation: Observation) -> tuple[float, float]:
        self._n_steps += 1
        return super().step(observation)


class PlottingPilot(CountingPilot):
    @staticmethod
    def plot_monitoring(monitoring: dict[str, np.ndarray], directory: Path, name: str):
        (directory / f"{name}_steps.txt").write_text(str(len(monitoring["step"])))


@pytest.mark.parametrize(
    ("pilot", "files"),
    [(CountingPilot, set()), (PlottingPilot, {"ego_a2_steps.txt"})],
    ids=["without_plots", "with_plots"],
)
def test_plot_other_pilot(
    pilot: type[DummyPilot], files: set[str], tmp_path: Path, monkeypatch
):
    monkeypatch.setitem(PILOTS, "other_pilot", pilot)

    result = simulate(A2, {"ego": {"pilot": "other_pilot"}})
    result.plot(tmp_path)

    assert result.pilots == {EGO_ID: "other_pilot"}
    assert len(result.monitoring[EGO_ID]["step"]) == result.termination_time_step
    assert {file.name for file in tmp_path.iterdir()} == files


def test_video_shows_every_time_step(tmp_path: Path):
    file = tmp_path / "a2.mp4"

    result = simulate(A2, recorder=VideoFile(file))

    n_images = cv2.VideoCapture(str(file)).get(cv2.CAP_PROP_FRAME_COUNT)
    assert n_images == result.termination_time_step + 1


@pytest.mark.parametrize("n_workers", [1, 2])
def test_batch(n_workers: int, tmp_path: Path):
    scenarios = [Scenario.from_x(A2), A1]
    config = {"termination_criteria": {"collision": False}}

    results = simulate_batch(scenarios, config, n_workers=n_workers, video_dir=tmp_path)

    assert [result.scenario_name for result in results] == ["a2", "a1"]
    assert results[0].termination_reason != "collision"
    assert {file.name for file in tmp_path.iterdir()} == {"a1.mp4", "a2.mp4"}


def test_batch_needs_a_worker():
    with pytest.raises(ValueError, match="n_workers"):
        simulate_batch([A1], n_workers=0)
