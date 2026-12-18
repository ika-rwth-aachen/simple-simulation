from pathlib import Path

from loguru import logger
from simple_scenario import Scenario
from tqdm import tqdm

from simple_simulation import VideoFile, simulate


def main() -> None:
    scenario_dir = Path(__file__).parent

    logger.info("Generate simulation run videos for example scenarios")

    for i in tqdm(range(3), desc="Execute simulation runs"):
        scenario_file = scenario_dir / f"example_scenario{i}.json"
        scenario = Scenario.from_x(scenario_file)
        scenario.render_gif(scenario_dir)

        video_file = scenario_dir / "videos" / f"{scenario.id}.mp4"
        simulate(scenario, recorder=VideoFile(video_file))

    logger.info("Simulation run videos saved to 'examples/videos/' directory")


if __name__ == "__main__":
    main()
