from pathlib import Path

from simple_simulation import VideoFile, simulate

DATA_DIR = Path(__file__).parent.parent / "test" / "test_data" / "simulation_config"
RESULT_DIR = Path(__file__).parent.parent / "results" / "closed_loop"


def run_closed_loop_simulation() -> None:
    """
    Simulate a highway where a pilot also drives one of the object vehicles.
    """
    result = simulate(
        DATA_DIR / "highway.json",
        config=DATA_DIR / "simulation_config.json",
        # Use LiveWindow() instead to watch the run while it is simulated
        recorder=VideoFile(RESULT_DIR / "highway.mp4"),
    )
    result.save(RESULT_DIR)
    result.plot(RESULT_DIR / "monitoring")


if __name__ == "__main__":
    run_closed_loop_simulation()
