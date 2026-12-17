import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from simple_simulation.recording import Recorder, VideoFile
from simple_simulation.simulation_core import SimulationCore

SCENARIO = Path(__file__).parent / "test_data" / "challenger_a" / "a2.json"


@pytest.fixture
def core() -> SimulationCore:
    core = SimulationCore(SCENARIO, silent=True)
    core.reset()
    return core


def test_core_does_not_need_opencv():
    code = (
        "import sys, simple_simulation.simulation_core; sys.exit('cv2' in sys.modules)"
    )

    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_scene(core: SimulationCore):
    core.step({"ego": (0.0, 0.0)})

    scene = core.scene

    assert scene.time_step == 1
    assert set(scene.vehicles) == {"ego", 0}
    assert scene.termination_reason is None


def test_reset_starts_over(core: SimulationCore):
    core.step({"ego": (0.0, 0.0)})

    core.reset()

    assert core.scene.time_step == 0
    assert core.action_list == []
    assert len(core.observation_list) == 1


def test_video_has_one_image_per_scene(core: SimulationCore, tmp_path: Path):
    path = tmp_path / "videos" / "a2.mp4"

    with VideoFile(path) as video:
        for _ in range(3):
            video.record(core.scene)
            core.step({"ego": (0.0, 0.0)})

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
