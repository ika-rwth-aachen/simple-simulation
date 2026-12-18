from pathlib import Path

import cv2
import pytest

from simple_simulation.recording import Recorder, VideoFile
from simple_simulation.simulation_core import SimulationCore
from simple_simulation.vehicle import EGO_ID

SCENARIO = Path(__file__).parent / "test_data" / "challenger_a" / "a2.json"


@pytest.fixture
def core() -> SimulationCore:
    return SimulationCore(SCENARIO)


def test_scene(core: SimulationCore):
    core.step({EGO_ID: (0.0, 0.0)})

    scene = core.scene

    assert scene.time_step == 1
    assert set(scene.vehicles) == {EGO_ID, 0}
    assert scene.termination_reason is None


def test_scene_and_observation_show_the_same_vehicles(core: SimulationCore):
    start = core.observation
    core.step({EGO_ID: (0.0, 0.0)})

    assert core.scene.vehicles == core.observation.vehicles
    assert core.observation.vehicles != start.vehicles


def test_video_has_one_image_per_scene(core: SimulationCore, tmp_path: Path):
    path = tmp_path / "videos" / "a2.mp4"

    with VideoFile(path) as video:
        for _ in range(3):
            video.record(core.scene)
            core.step({EGO_ID: (0.0, 0.0)})

    capture = cv2.VideoCapture(str(path))
    images = []
    while (frame := capture.read())[0]:
        images.append(frame[1])
    assert len(images) == 3
    # The vehicles are drawn in color, the road in grey
    assert all((image.max(axis=2) - image.min(axis=2)).max() > 100 for image in images)


def test_recorder_is_closed_when_the_run_fails():
    class FakeRecorder(Recorder):
        closed = False

        def record(self, scene) -> None:  # noqa: ARG002
            raise RuntimeError

        def close(self) -> None:
            self.closed = True

    recorder = FakeRecorder()
    with pytest.raises(RuntimeError), recorder:
        recorder.record(None)

    assert recorder.closed
