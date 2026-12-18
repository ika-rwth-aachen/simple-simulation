from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING

import orjson

from .monitor_plots import save_monitor_plots

if TYPE_CHECKING:
    import numpy as np

    from .vehicle import VehicleId


@dataclass(frozen=True)
class SimulationResult:
    """
    The outcome of one run.

    dhw_min, thw_min, ttc_min: The smallest values to the lead vehicle during the run.
        They are infinite if there never was one.
    ego_states: The state of the ego at every time step and the action that followed.
    monitoring: What the pilot of each driven vehicle recorded, by vehicle id.
    """

    scenario_name: str
    termination_reason: str
    termination_time_step: int
    collision_vehicle_id: int | None
    dhw_min: float
    thw_min: float
    ttc_min: float
    ego_states: list[dict]
    monitoring: dict[VehicleId, dict[str, np.ndarray]] = field(repr=False)

    def save(self, directory: str | Path) -> Path:
        """
        Write everything except the monitoring to <scenario_name>.json. Infinite
        values become null.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        file = directory / f"{self.scenario_name}.json"

        content = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != "monitoring"
        }
        file.write_bytes(
            orjson.dumps(
                content, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_INDENT_2
            )
        )

        return file

    def plot(self, directory: str | Path) -> None:
        """
        Plot the monitoring of every pilot that recorded something.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        for vehicle_id, values in self.monitoring.items():
            if values:
                save_monitor_plots(
                    values, directory, f"{vehicle_id}_{self.scenario_name}"
                )
