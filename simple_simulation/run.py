from __future__ import annotations

import math
import multiprocessing as mp
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from loguru import logger
from simple_scenario import Scenario
from tqdm import tqdm

from .configuration import Configuration
from .pilots import PILOTS
from .recording import VideoFile
from .result import EgoState, SimulationResult
from .simulation_core import SimulationCore
from .vehicle import EGO_ID

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .recording import Recorder


def simulate(
    scenario: str | Path | dict | Scenario,
    config: str | Path | dict | Configuration | None = None,
    recorder: Recorder | None = None,
) -> SimulationResult:
    """
    Simulate one scenario until it terminates.

    scenario: A scenario, its config or its file.
    config: Who drives which vehicle and what ends the run, see Configuration.
    recorder: Shows or stores the run, e.g. VideoFile or LiveWindow. It is closed at the
        end of the run.
    """
    start_time = perf_counter()

    with recorder or nullcontext():
        core = SimulationCore(scenario, Configuration.load(config))
        pilots = {
            vehicle_id: PILOTS[actor.pilot](
                core.dt, core.vehicle_parameters[vehicle_id], vehicle_id
            )
            for vehicle_id, actor in core.actors.items()
            if actor.is_driven
        }
        logger.info("Simulate scenario {}", core.scenario_name)

        if recorder is not None:
            recorder.record(core.scene)

        ego_states = []
        metrics = []
        while core.termination_status.reason is None:
            observation = core.observation
            actions = {
                vehicle_id: pilot.step(observation)
                for vehicle_id, pilot in pilots.items()
            }
            ego_states.append(
                EgoState(**asdict(observation.vehicles[EGO_ID]), action=actions[EGO_ID])
            )

            core.step(actions)
            metrics.append(core.metrics)
            if recorder is not None:
                recorder.record(core.scene)

    logger.info(
        "Scenario {} ended after {:.1f}s: {} (execution time: {:.1f}s)",
        core.scenario_name,
        core.time_step * core.dt,
        core.termination_status.reason,
        perf_counter() - start_time,
    )

    return SimulationResult(
        scenario_name=core.scenario_name,
        termination_reason=core.termination_status.reason,
        termination_time_step=core.time_step,
        collision_vehicle_id=core.termination_status.collision_vehicle_id,
        **{
            f"{name}_min": min((values[name] for values in metrics), default=math.inf)
            for name in ("dhw", "thw", "ttc")
        },
        ego_states=ego_states,
        pilots={vehicle_id: core.actors[vehicle_id].pilot for vehicle_id in pilots},
        monitoring={
            vehicle_id: pilot.monitoring for vehicle_id, pilot in pilots.items()
        },
    )


def simulate_batch(
    scenarios: Iterable[str | Path | dict | Scenario],
    config: str | Path | dict | Configuration | None = None,
    n_workers: int = 1,
    video_dir: str | Path | None = None,
) -> list[SimulationResult]:
    """
    Simulate many scenarios, optionally in parallel. The results have the order of the
    scenarios.

    n_workers: Scripts that use more than one worker need an `if __name__ == "__main__"`
        guard, because every worker imports the script again.
    video_dir: Where to store a video of every run, named by the id of the scenario.
    """
    if int(n_workers) != n_workers or n_workers < 1:
        msg = f"n_workers must be a positive integer, not {n_workers}"
        raise ValueError(msg)

    # Scenario objects cannot be sent to other processes, but their configs can
    scenarios = [s.config if isinstance(s, Scenario) else s for s in scenarios]
    run = partial(
        _simulate_with_video, config=Configuration.load(config), video_dir=video_dir
    )

    if n_workers == 1:
        return [run(scenario) for scenario in tqdm(scenarios)]

    n_workers = min(n_workers, max(1, mp.cpu_count() - 1))
    logger.info("Simulate {} scenarios with {} workers", len(scenarios), n_workers)
    # Forked processes can hang, because the libraries have already started threads
    with mp.get_context("spawn").Pool(n_workers, maxtasksperchild=1) as pool:
        return list(tqdm(pool.imap(run, scenarios), total=len(scenarios)))


def _simulate_with_video(
    scenario: str | Path | dict,
    config: Configuration,
    video_dir: str | Path | None,
) -> SimulationResult:
    if video_dir is None:
        return simulate(scenario, config)

    scenario = Scenario.from_x(scenario)
    return simulate(scenario, config, VideoFile(Path(video_dir) / f"{scenario.id}.mp4"))
