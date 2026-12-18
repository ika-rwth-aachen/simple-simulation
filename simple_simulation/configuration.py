from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from .pilots import PILOTS
from .vehicle import EGO_ID

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from .vehicle import VehicleId

TRAJECTORY_MODEL = "traj"
DRIVEN_MODELS = ("ks", "st", "mb")


@dataclass(frozen=True)
class Actor:
    """
    How one vehicle moves: either a pilot drives a dynamics model, or the vehicle
    follows the trajectory from the scenario and has no pilot.
    """

    dynamics_model: str
    pilot: str | None

    @property
    def is_driven(self) -> bool:
        return self.pilot is not None


DEFAULT_EGO = Actor("ks", "highway_pilot")
DEFAULT_OBJECT = Actor(TRAJECTORY_MODEL, None)


@dataclass(frozen=True)
class TerminationCriteria:
    """
    The optional criteria. A run always ends when the scenario is over (timeout).
    """

    off_road: bool = True
    collision: bool = True
    goal_reached: bool = True
    standstill: bool = True


@dataclass(frozen=True)
class Configuration:
    """
    Who drives which vehicle and what ends a run.

    Object vehicles are named by their vehicle_id in the scenario.
    """

    ego: Actor = DEFAULT_EGO
    default_object: Actor = DEFAULT_OBJECT
    specific_objects: Mapping[int, Actor] = field(default_factory=dict)
    termination_criteria: TerminationCriteria = field(
        default_factory=TerminationCriteria
    )

    @classmethod
    def load(cls, source: Configuration | str | Path | dict | None) -> Configuration:
        """
        Read a configuration from a json file or a dict. Missing keys get the
        defaults, unknown keys and values are an error.
        """
        if source is None:
            return cls()
        if isinstance(source, cls):
            return source
        if isinstance(source, str | Path):
            source = orjson.loads(Path(source).read_bytes())

        # The section of the ego is named by its vehicle id
        _check_keys(
            "configuration", source, ("termination_criteria", EGO_ID, "objects")
        )

        default_object, specific_objects = _read_objects(source.get("objects", {}))

        return cls(
            ego=_read_ego(source.get(EGO_ID, {})),
            default_object=default_object,
            specific_objects=specific_objects,
            termination_criteria=_read_termination_criteria(
                source.get("termination_criteria", {})
            ),
        )

    def actors(self, vehicle_ids: Iterable[int]) -> dict[VehicleId, Actor]:
        """
        The actor of the ego and of every object vehicle of a scenario.
        """
        vehicle_ids = list(vehicle_ids)

        unknown_ids = set(self.specific_objects) - set(vehicle_ids)
        if unknown_ids:
            msg = f"The scenario has no vehicles with the ids {sorted(unknown_ids)} from 'specific_objects'. It has: {vehicle_ids}"
            raise ValueError(msg)

        return {EGO_ID: self.ego} | {
            vehicle_id: self.specific_objects.get(vehicle_id, self.default_object)
            for vehicle_id in vehicle_ids
        }


def _read_ego(section: dict[str, Any]) -> Actor:
    _check_keys(EGO_ID, section, ("pilot", "dynamics_model"))

    dynamics_model = section.get("dynamics_model", DEFAULT_EGO.dynamics_model)
    if dynamics_model == TRAJECTORY_MODEL:
        msg = "The ego cannot follow a trajectory, because the scenario does not contain one for it."
        raise ValueError(msg)

    return _create_actor(
        EGO_ID, dynamics_model, section.get("pilot", DEFAULT_EGO.pilot)
    )


def _read_objects(section: dict[str, Any]) -> tuple[Actor, dict[int, Actor]]:
    _check_keys(
        "objects",
        section,
        ("default_pilot", "default_dynamics_model", "specific_objects"),
    )

    # The default pilot only matters for objects that are driven.
    default_pilot = section.get("default_pilot", "highway_pilot")
    default_dynamics_model = section.get("default_dynamics_model", TRAJECTORY_MODEL)
    _check_value("pilot of 'objects'", default_pilot, PILOTS)

    def create_object(name: str, dynamics_model: str, pilot: str | None) -> Actor:
        if pilot is None and dynamics_model != TRAJECTORY_MODEL:
            pilot = default_pilot
        return _create_actor(name, dynamics_model, pilot)

    specific_objects = {}
    for key, entry in section.get("specific_objects", {}).items():
        name = f"objects.specific_objects.{key}"
        vehicle_id = _read_vehicle_id(key)
        if vehicle_id in specific_objects:
            msg = f"'objects.specific_objects' names vehicle {vehicle_id} twice."
            raise ValueError(msg)
        _check_keys(name, entry, ("pilot", "dynamics_model"))
        specific_objects[vehicle_id] = create_object(
            name,
            entry.get("dynamics_model", default_dynamics_model),
            entry.get("pilot"),
        )

    return create_object("objects", default_dynamics_model, None), specific_objects


def _read_vehicle_id(key: object) -> int:
    """
    Keys in json are strings, so a vehicle id is accepted as "1" as well as 1.
    """
    if isinstance(key, int) and not isinstance(key, bool):
        return key
    if isinstance(key, str) and re.fullmatch(r"-?[0-9]+", key):
        return int(key)

    msg = f"The keys of 'objects.specific_objects' are the integer vehicle ids from the scenario, not {key!r}."
    if key == EGO_ID:
        msg += f" The ego is configured in '{EGO_ID}'."
    raise ValueError(msg)


def _read_termination_criteria(section: dict[str, Any]) -> TerminationCriteria:
    _check_keys(
        "termination_criteria", section, [f.name for f in fields(TerminationCriteria)]
    )
    for key, value in section.items():
        if not isinstance(value, bool):
            msg = f"'termination_criteria.{key}' must be true or false, not {value!r}"
            raise TypeError(msg)

    return TerminationCriteria(**section)


def _create_actor(name: str, dynamics_model: str, pilot: str | None) -> Actor:
    _check_value(
        f"dynamics model of '{name}'",
        dynamics_model,
        (*DRIVEN_MODELS, TRAJECTORY_MODEL),
    )
    if dynamics_model == TRAJECTORY_MODEL:
        if pilot is not None:
            msg = f"'{name}' follows its trajectory ('{TRAJECTORY_MODEL}') and cannot have a pilot."
            raise ValueError(msg)
    else:
        _check_value(f"pilot of '{name}'", pilot, PILOTS)

    return Actor(dynamics_model, pilot)


def _check_keys(name: str, section: dict[str, Any], allowed: Iterable[str]) -> None:
    if not isinstance(section, dict):
        msg = f"'{name}' must be a dict, not {type(section).__name__}"
        raise TypeError(msg)

    unknown_keys = set(section) - set(allowed)
    if unknown_keys:
        msg = f"Unknown keys in '{name}': {sorted(unknown_keys)}. Choose from: {list(allowed)}"
        raise ValueError(msg)


def _check_value(name: str, value: str, allowed: Iterable[str]) -> None:
    if value not in allowed:
        msg = f"Unknown {name}: {value!r}. Choose from: {list(allowed)}"
        raise ValueError(msg)
