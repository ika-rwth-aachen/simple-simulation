from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from commonroad_dc import pycrcc
from commonroad_dc.boundary import boundary
from simple_scenario import Scenario

from simple_simulation.configuration import EGO_ID, TRAJECTORY_MODEL, Configuration

from .commonroad_vehicle_model import CommonRoadVehicleModel
from .scene import Scene
from .termination_status import TerminationStatus
from .trajectory_vehicle_model import TrajectoryVehicleModel
from .vehicle_state import VehicleState

if TYPE_CHECKING:
    from pathlib import Path

    from commonroad.geometry.shape import Rectangle
    from commonroad.scenario.state import State

    from simple_simulation.configuration import Actor

    from .vehicle_dynamics_object import VehicleDynamicsObject

STANDSTILL_VELOCITY = 1 / 3.6


class SimulationCore:
    """
    Moves the vehicles of one scenario and checks when the run is over.

    Starts at time step 0. reset() goes back there.
    """

    def __init__(
        self,
        scenario: str | Path | dict | Scenario,
        configuration: Configuration | None = None,
    ) -> None:
        simple_scenario = Scenario.from_x(scenario)
        cr_interface = simple_scenario.get_cr_interface()

        self._scenario_name = simple_scenario.id
        self._scenario = cr_interface.scenario
        self._lanelet_network_wrapper = cr_interface.lanelet_network_wrapper
        self._dt = self._scenario.dt
        self._ego_initial_state = cr_interface.planning_problem.initial_state

        goal_states = cr_interface.planning_problem.goal.state_list
        if len(goal_states) != 1:
            msg = "Only one goal region allowed."
            raise ValueError(msg)
        self._goal = goal_states[0].position
        # reset() is already time step 0. If there are 200 time steps in total, 199 is the last one.
        self._last_time_step = goal_states[0].time_step.end - 1

        # Both lists have the same order
        self._dynamic_obstacles = {
            vehicle.id: dynamic_obstacle
            for vehicle, dynamic_obstacle in zip(
                simple_scenario.vehicles, self._scenario.dynamic_obstacles, strict=True
            )
        }

        configuration = configuration or Configuration()
        self._criteria = configuration.termination_criteria
        self._actors = configuration.actors(self._dynamic_obstacles)

        self._goal_collision_object = _create_collision_object(self._goal)
        _, self._road_boundary_collision_object = (
            boundary.create_road_boundary_obstacle(self._scenario)
        )

        self.reset()

    @property
    def scenario_name(self) -> str:
        return self._scenario_name

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def time_step(self) -> int:
        return self._time_step

    @property
    def actors(self) -> dict[str | int, Actor]:
        return dict(self._actors)

    @property
    def termination_status(self) -> TerminationStatus:
        return self._termination_status

    @property
    def scene(self) -> Scene:
        return Scene(
            scenario_name=self._scenario_name,
            time_step=self._time_step,
            dt=self._dt,
            lanelet_network=self._scenario.lanelet_network,
            goal=self._goal,
            vehicles={
                vehicle_id: vehicle.observation
                for vehicle_id, vehicle in self._vehicles.items()
            },
            termination_reason=self._termination_status.reason,
        )

    def reset(self) -> dict:
        """
        Go back to time step 0 and return the first observation.
        """
        self._time_step = 0
        self._vehicles = {
            vehicle_id: self._create_vehicle(vehicle_id, actor)
            for vehicle_id, actor in self._actors.items()
        }
        self._termination_status = TerminationStatus(
            off_road=self._criteria.off_road and not self._is_ego_on_a_lane()
        )

        return self._observe()

    def step(self, actions: dict[str | int, tuple[float, float]]) -> dict:
        """
        Advance all vehicles by one time step and return the next observation.

        actions: Steering rate and acceleration of every driven vehicle.
        """
        driven_ids = {i for i, actor in self._actors.items() if actor.is_driven}
        if set(actions) != driven_ids:
            msg = f"Expected actions for {driven_ids}, got actions for {set(actions)}"
            raise ValueError(msg)

        for vehicle_id, vehicle in self._vehicles.items():
            vehicle.step(*actions.get(vehicle_id, ()))

        self._time_step += 1
        self._termination_status = self._check_termination()

        return self._observe()

    @property
    def metrics(self) -> dict[str, float]:
        """
        DHW, THW and TTC of the ego to its lead vehicle, infinite without one. They are
        measured from bumper to bumper and 0 when the vehicles touch.
        """
        dhw = np.inf
        thw = np.inf
        ttc = np.inf

        lanelet_wrapper = self._lanelet_network_wrapper
        other_obj_obs = self._observe()["dynamic_objects"]
        ego_obs = other_obj_obs.pop(EGO_ID)

        # Find lead vehicle
        ego_llt_id = lanelet_wrapper.find_lanelet_id_by_position(
            ego_obs["x"], ego_obs["y"]
        )
        surrounding_vehicles = lanelet_wrapper.find_surrounding_vehicles(
            ego_obs["x"], ego_obs["y"], other_obj_obs
        )
        lead_vehicle = surrounding_vehicles.lead

        if lead_vehicle:
            ego_s, _ = lanelet_wrapper.from_cart_to_llt_frenet(
                ego_llt_id, ego_obs["x"], ego_obs["y"]
            )
            lead_s, _ = lanelet_wrapper.from_cart_to_llt_frenet(
                ego_llt_id, lead_vehicle["x"], lead_vehicle["y"]
            )

            half_lengths = (ego_obs["length"] + lead_vehicle["length"]) / 2
            dhw = max(0.0, lead_s - ego_s - half_lengths)
            thw = dhw / ego_obs["v"] if ego_obs["v"] > 0 else np.inf

            dv = ego_obs["v"] - lead_vehicle["v"]

            if dv > 0:
                ttc = dhw / dv

        return {"dhw": float(dhw), "thw": float(thw), "ttc": float(ttc)}

    def _create_vehicle(
        self, vehicle_id: str | int, actor: Actor
    ) -> VehicleDynamicsObject:
        if actor.dynamics_model == TRAJECTORY_MODEL:
            dynamic_obstacle = self._dynamic_obstacles[vehicle_id]
            return TrajectoryVehicleModel(
                0,
                _to_vehicle_state(dynamic_obstacle.initial_state),
                self._dt,
                state_list_after_initial_step=[
                    _to_vehicle_state(state)
                    for state in dynamic_obstacle.prediction.trajectory.state_list
                ],
            )

        if vehicle_id == EGO_ID:
            initial_state = self._ego_initial_state
        else:
            initial_state = self._dynamic_obstacles[vehicle_id].initial_state

        return CommonRoadVehicleModel(
            0,
            _to_vehicle_state(initial_state),
            self._dt,
            vehicle_dynamics_model_name=actor.dynamics_model,
        )

    def _observe(self) -> dict:
        return {
            "general": {"dt": self._dt},
            "road": {"lanelet_map": self._scenario.lanelet_network},
            "dynamic_objects": {
                vehicle_id: vehicle.observation.asdict(filter_non_available=True)
                for vehicle_id, vehicle in self._vehicles.items()
            },
        }

    def _is_ego_on_a_lane(self) -> bool:
        """
        Only needed for the start. From then on, the ego has to cross the road boundary
        to leave the road.
        """
        ego = self._vehicles[EGO_ID].state
        (lanelet_ids,) = self._scenario.lanelet_network.find_lanelet_by_position(
            [np.array([ego.x, ego.y])]
        )
        return len(lanelet_ids) > 0

    def _check_termination(self) -> TerminationStatus:
        collision_objects = {
            vehicle_id: _create_collision_object(vehicle.shape)
            for vehicle_id, vehicle in self._vehicles.items()
        }
        ego = collision_objects.pop(EGO_ID)
        collision_vehicle_id = next(
            (i for i, other in collision_objects.items() if ego.collide(other)), None
        )

        criteria = self._criteria
        status = TerminationStatus(
            timeout=self._time_step >= self._last_time_step,
            off_road=criteria.off_road
            and self._road_boundary_collision_object.collide(ego),
            goal_reached=criteria.goal_reached
            and ego.collide(self._goal_collision_object),
            standstill=criteria.standstill
            and self._vehicles[EGO_ID].state.v < STANDSTILL_VELOCITY,
        )
        if criteria.collision and collision_vehicle_id is not None:
            status.collision = True
            status.collision_vehicle_id = collision_vehicle_id

        return status


def _to_vehicle_state(state: State) -> VehicleState:
    return VehicleState(
        x=state.position[0],
        y=state.position[1],
        delta=0.0,
        v=state.velocity,
        theta=state.orientation,
    )


def _create_collision_object(shape: Rectangle) -> pycrcc.RectOBB:
    return pycrcc.RectOBB(
        shape.length / 2, shape.width / 2, shape.orientation, *shape.center
    )
