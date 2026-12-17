from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np
from commonroad_dc import pycrcc
from commonroad_dc.boundary import boundary
from commonroad_dc.collision.trajectory_queries.trajectory_queries import (
    obb_enclosure_polygons_static,
)
from loguru import logger
from simple_scenario import Scenario

from simple_simulation.configuration import EGO_ID, TRAJECTORY_MODEL, Configuration

from .commonroad_vehicle_model import CommonRoadVehicleModel
from .scene import Scene
from .termination_status import TerminationStatus
from .trajectory_vehicle_model import TrajectoryVehicleModel
from .vehicle_state import VehicleState

if TYPE_CHECKING:
    from pathlib import Path

    from commonroad.scenario.obstacle import DynamicObstacle
    from commonroad.scenario.state import State

    from simple_simulation.configuration import Actor

    from .vehicle_dynamics_object import VehicleDynamicsObject


class SimulationCore:
    """
    Lightweight simulation using CommonRoad vehicle models.
    """

    def __init__(
        self,
        scenario_or_config: str | Path | dict | Scenario,
        configuration: Configuration | None = None,
        i_job: int | None = None,
        silent: bool = False,
    ) -> None:
        self._verbose = not silent

        if self._verbose:
            logger.info("Create {}", self.__class__.__name__)

        self._i_job = i_job

        self._scenario_or_config = scenario_or_config

        self._configuration = (
            configuration if configuration is not None else Configuration()
        )

        # Lazy loading to allow initialization of many SimulationCores before starting the simulation.
        self._scenario_name = None
        self._scenario = None
        self._planning_problem = None
        self._lanelet_network_wrapper = None

        self._time_step = None
        self._termination_status = None

        # Object vehicles by their vehicle_id in the scenario
        self._dynamic_obstacles = None
        self._actors = None

        # Vehicle Dynamic Simulators
        self._vehicle_dynamics_objects = None

        # Collision objects
        self._road_inclusion_polygon_group = None
        self._road_boundary_collision_object = None
        self._goal_region_collision_object = None

        self._ego_vehicle_collision_object = None
        self._object_vehicle_collision_objects = None

        # History
        self._action_list = None
        self._obs_list = None

    @property
    def action_list(self) -> list:
        return deepcopy(self._action_list)

    @property
    def observation_list(self) -> list:
        return deepcopy(self._obs_list)

    @property
    def actors(self) -> dict[str | int, Actor]:
        """The actor of every vehicle, available after reset()."""
        return dict(self._actors)

    @property
    def scene(self) -> Scene:
        """What is visible at the current time step, available after reset()."""
        return Scene(
            scenario_name=self._scenario_name,
            time_step=self._time_step,
            dt=self._dt,
            lanelet_network=self._scenario.lanelet_network,
            goal=self._planning_problem.goal.state_list[0].position,
            vehicles={
                vehicle_id: vehicle_dynamics_object.observation
                for vehicle_id, vehicle_dynamics_object in self._vehicle_dynamics_objects.items()
            },
            termination_reason=self._termination_status.reason,
        )

    def reset(self) -> dict:
        if self._verbose:
            logger.info("{}Reset {}", self._get_job_str(), self.__class__.__name__)

        self._action_list = []
        self._obs_list = []

        # Load simple scenario (lazy loading)
        simple_scenario = Scenario.from_x(self._scenario_or_config)

        # Extract common road (CR) scenario (that is built up automatically inside of the simple scenario), because the simulation needs a CR scenario
        self._scenario_name = simple_scenario.id
        self._scenario = simple_scenario.get_cr_interface().scenario
        self._planning_problem = simple_scenario.get_cr_interface().planning_problem
        self._lanelet_network_wrapper = (
            simple_scenario.get_cr_interface().lanelet_network_wrapper
        )

        self._termination_status = TerminationStatus()

        self._time_step = 0
        self._dt = self._scenario.dt

        # Both lists have the same order
        self._dynamic_obstacles = {
            vehicle.id: dynamic_obstacle
            for vehicle, dynamic_obstacle in zip(
                simple_scenario.vehicles, self._scenario.dynamic_obstacles, strict=True
            )
        }
        self._actors = self._configuration.actors(self._dynamic_obstacles)

        # Init all vehicle simulators
        self._vehicle_dynamics_objects = self._create_vehicle_dynamics_objects()

        obs = self._observe()
        self._obs_list.append(obs)

        self._update_collision_objects()

        return obs

    def step(
        self, actions: dict[str | int, tuple[float, float]]
    ) -> tuple[dict, None, bool, dict]:
        """
        Advance all vehicles by one time step.

        actions: Steering rate and acceleration of every driven vehicle.
        """
        driven_ids = {do_id for do_id, a in self._actors.items() if a.is_driven}
        if set(actions) != driven_ids:
            msg = f"Expected actions for {driven_ids}, got actions for {set(actions)}"
            raise ValueError(msg)

        if self._verbose:
            logger.info(
                "{}Step {} (time step: {} -> {})",
                self._get_job_str(),
                self.__class__.__name__,
                self._time_step,
                self._time_step + 1,
            )

        self._action_list.append(actions)

        # Actual update to states
        for do_id, vehicle_dynamics_object in self._vehicle_dynamics_objects.items():
            vehicle_dynamics_object.step(*actions.get(do_id, ()))

        self._time_step += 1

        obs = self._observe()
        self._obs_list.append(obs)

        reward = None

        self._update_collision_objects()
        done = self._check_termination()
        info = self._create_info_dict()

        return obs, reward, done, info

    def _create_vehicle_dynamics_objects(
        self,
    ) -> dict[str | int, VehicleDynamicsObject]:
        if self._verbose:
            logger.info("Create vehicle dynamics objects")

        initial_states = {EGO_ID: self._planning_problem.initial_state} | {
            vehicle_id: dynamic_obstacle.initial_state
            for vehicle_id, dynamic_obstacle in self._dynamic_obstacles.items()
        }

        return {
            vehicle_id: self._create_vehicle_dynamics_object(
                actor,
                initial_states[vehicle_id],
                self._dynamic_obstacles.get(vehicle_id),
            )
            for vehicle_id, actor in self._actors.items()
        }

    def _create_vehicle_dynamics_object(
        self,
        actor: Actor,
        initial_state: State,
        dynamic_obstacle: DynamicObstacle | None,
    ) -> VehicleDynamicsObject:
        if actor.dynamics_model == TRAJECTORY_MODEL:
            return TrajectoryVehicleModel(
                self._time_step,
                self._to_vehicle_state(initial_state),
                self._dt,
                state_list_after_initial_step=[
                    self._to_vehicle_state(state)
                    for state in dynamic_obstacle.prediction.trajectory.state_list
                ],
            )

        return CommonRoadVehicleModel(
            self._time_step,
            self._to_vehicle_state(initial_state),
            self._dt,
            vehicle_dynamics_model_name=actor.dynamics_model,
        )

    @staticmethod
    def _to_vehicle_state(state: State) -> VehicleState:
        return VehicleState(
            x=state.position[0],
            y=state.position[1],
            delta=0.0,
            v=state.velocity,
            theta=state.orientation,
        )

    def _observe(self) -> dict:
        lanelet_map = None
        if self._time_step == 0:
            lanelet_map = self._scenario.lanelet_network

        dynamic_objects_observation = {}
        for do_id, vehicle_dynamics_object in self._vehicle_dynamics_objects.items():
            dynamic_objects_observation[do_id] = (
                vehicle_dynamics_object.observation.asdict(filter_non_available=True)
            )

        obs = {
            "general": {"dt": self._dt},
            "road": {"lanelet_map": lanelet_map},
            "dynamic_objects": dynamic_objects_observation,
        }

        return obs

    def _update_collision_objects(self) -> None:
        # Road and goal
        if self._time_step == 0:
            self._road_inclusion_polygon_group = boundary.create_road_polygons(
                self._scenario,
                method="lane_polygons",
                buffer=1,
                resample=1,
                triangulate=False,
            )
            _, self._road_boundary_collision_object = (
                boundary.create_road_boundary_obstacle(self._scenario)
            )

            if len(self._planning_problem.goal.state_list) != 1:
                msg = "Only one goal region allowed."
                raise Exception(msg)

            goal_state_rect = self._planning_problem.goal.state_list[0].position
            self._goal_region_collision_object = pycrcc.RectOBB(
                goal_state_rect.length / 2,
                goal_state_rect.width / 2,
                goal_state_rect.orientation,
                goal_state_rect.center[0],
                goal_state_rect.center[1],
            )

        # Collision objects
        self._object_vehicle_collision_objects = {}

        for do_id, vehicle_dynamics_obj in self._vehicle_dynamics_objects.items():
            obj_observation = vehicle_dynamics_obj.observation
            collision_obj = pycrcc.RectOBB(
                obj_observation.length / 2,
                obj_observation.width / 2,
                obj_observation.theta,
                obj_observation.x,
                obj_observation.y,
            )
            if do_id == "ego":
                self._ego_vehicle_collision_object = collision_obj
            else:
                self._object_vehicle_collision_objects[do_id] = collision_obj

    def _check_termination(self) -> bool:
        done = False

        # Offroad check
        if self._configuration.termination_criteria.off_road and self._time_step == 0:
            self._termination_status.is_offroad = not obb_enclosure_polygons_static(
                self._road_inclusion_polygon_group, self._ego_vehicle_collision_object
            )

        if self._configuration.termination_criteria.off_road:
            self._termination_status.is_offroad = (
                self._termination_status.is_offroad
                or self._road_boundary_collision_object.collide(
                    self._ego_vehicle_collision_object
                )
            )

        # Collision check
        if self._configuration.termination_criteria.collision:
            for do_id, collision_obj in self._object_vehicle_collision_objects.items():
                is_collision_with_this_obj = self._ego_vehicle_collision_object.collide(
                    collision_obj
                )
                if is_collision_with_this_obj:
                    if self._verbose:
                        logger.info("Collision with object vehicle {}", do_id)
                    self._termination_status.collision_obj_id = do_id
                self._termination_status.is_collision = (
                    self._termination_status.is_collision or is_collision_with_this_obj
                )

        # Timeout check; reset is already time_step 0, if there are 200 time_steps in total, 199 is the last one.
        max_time = (
            max(
                [
                    state.time_step.end
                    for state in self._planning_problem.goal.state_list
                ]
            )
            - 1
        )

        self._termination_status.is_time_out = self._time_step >= max_time

        # Goal reached check
        if self._configuration.termination_criteria.goal_reached:
            self._termination_status.is_goal_reached = (
                self._ego_vehicle_collision_object.collide(
                    self._goal_region_collision_object
                )
            )

        # Standstill check
        if self._configuration.termination_criteria.standstill:
            self._termination_status.is_standstill = self._vehicle_dynamics_objects[
                "ego"
            ].state.v < (1 / 3.6)

        done = self._termination_status.is_terminated()

        return done

    def _create_info_dict(self) -> dict:
        # Calculate DHW, THW, TTC
        dhw = np.inf
        thw = np.inf
        ttc = np.inf

        lanelet_wrapper = self._lanelet_network_wrapper
        cur_do_obs = self._obs_list[-1]["dynamic_objects"]
        ego_obs = cur_do_obs["ego"]

        other_obj_obs = {
            do_id: obj for do_id, obj in cur_do_obs.items() if do_id != "ego"
        }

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

            dhw = np.round(lead_s - ego_s, 2)
            thw = np.round(dhw / ego_obs["v"], 4) if ego_obs["v"] > 0 else np.inf

            dv = ego_obs["v"] - lead_vehicle["v"]

            if dv > 0:
                ttc = np.round(dhw / dv, 4)

        info = {
            "time_step": self._time_step,
            "termination_status": self._termination_status.asdict(),
            "dhw": dhw,
            "thw": thw,
            "ttc": ttc,
        }

        return info

    def _get_job_str(self) -> str:
        job_str = ""
        if self._i_job is not None:
            job_str = f"Job {self._i_job:05d}: "
        return job_str
