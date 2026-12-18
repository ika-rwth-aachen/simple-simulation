from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING

import orjson

from .pilots import PILOTS
from .vehicle import VehicleState

if TYPE_CHECKING:
    import numpy as np

    from .vehicle import VehicleId


@dataclass(frozen=True)
class EgoState(VehicleState):
    """
    The state of the ego at one time step and the action that its pilot chose in it.

    action: Steering rate (rad/s) and acceleration (m/s^2).
    """

    action: tuple[float, float]


@dataclass(frozen=True)
class SimulationResult:
    """
    The outcome of one run.

    dhw_min, thw_min, ttc_min: The smallest values to the lead vehicle during the run.
        They are infinite if there never was one.
    ego_states: The state of the ego at every time step and the action that followed.
    pilots: The name of the pilot of each driven vehicle in PILOTS, by vehicle id.
    monitoring: What the pilot of each driven vehicle recorded, by vehicle id.
    """

    scenario_name: str
    termination_reason: str
    termination_time_step: int
    collision_vehicle_id: int | None
    dhw_min: float
    thw_min: float
    ttc_min: float
    ego_states: list[EgoState]
    pilots: dict[VehicleId, str]
    monitoring: dict[VehicleId, dict[str, np.ndarray]] = field(repr=False)

    def save(self, directory: str | Path) -> Path:
        """
        Write everything except pilots and monitoring to <scenario_name>.json. Infinite
        values become null, every ego state becomes an object with its attributes as
        keys.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        file = directory / f"{self.scenario_name}.json"

        content = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in {"pilots", "monitoring"}
        }
        file.write_bytes(
            orjson.dumps(
                content, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_INDENT_2
            )
        )

        return file

    def plot(self, directory: str | Path) -> None:
        """
        Plot the monitoring of every pilot that recorded something, with the
        plot_monitoring() of its class. The files are named
        <vehicle_id>_<scenario_name>_<plot>.png. Pilots without own plots add none.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        for vehicle_id, values in self.monitoring.items():
            if values:
                PILOTS[self.pilots[vehicle_id]].plot_monitoring(
                    values, directory, f"{vehicle_id}_{self.scenario_name}"
                )
