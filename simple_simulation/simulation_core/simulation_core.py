from __future__ import annotations

import math
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from commonroad_dc import pycrcc
from commonroad_dc.boundary import boundary
from simple_scenario import Scenario

from simple_simulation.configuration import TRAJECTORY_MODEL, Configuration
from simple_simulation.observation import Observation
from simple_simulation.traffic_situation import TrafficSituation
from simple_simulation.vehicle import EGO_ID, VehicleParameters, VehicleState

from .commonroad_vehicle_model import CommonRoadVehicleModel
from .scene import Scene
from .termination_status import TerminationStatus
from .trajectory_vehicle_model import TrajectoryVehicleModel

if TYPE_CHECKING:
    from pathlib import Path

    from commonroad.geometry.shape import Rectangle
    from commonroad.scenario.state import State

    from simple_simulation.configuration import Actor
    from simple_simulation.vehicle import VehicleId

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

        self._vehicle_parameters = {
            EGO_ID: VehicleParameters.from_scenario(simple_scenario.ego_configuration)
        } | {
            vehicle.id: VehicleParameters.from_scenario(vehicle)
            for vehicle in simple_scenario.vehicles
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
    def actors(self) -> dict[VehicleId, Actor]:
        return dict(self._actors)

    @property
    def vehicle_parameters(self) -> dict[VehicleId, VehicleParameters]:
        return dict(self._vehicle_parameters)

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
                vehicle_id: vehicle.state
                for vehicle_id, vehicle in self._vehicles.items()
            },
            termination_reason=self._termination_status.reason,
        )

    def reset(self) -> Observation:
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

    def step(self, actions: dict[VehicleId, tuple[float, float]]) -> Observation:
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
        if not self._is_ego_on_a_lane():
            return {"dhw": math.inf, "thw": math.inf, "ttc": math.inf}

        situation = TrafficSituation.perceive(self._observe(), EGO_ID)

        return {"dhw": situation.dhw, "thw": situation.thw, "ttc": situation.ttc}

    def _create_vehicle(
        self, vehicle_id: VehicleId, actor: Actor
    ) -> VehicleDynamicsObject:
        parameters = self._vehicle_parameters[vehicle_id]

        if actor.dynamics_model == TRAJECTORY_MODEL:
            dynamic_obstacle = self._dynamic_obstacles[vehicle_id]
            states = [dynamic_obstacle.initial_state]
            if dynamic_obstacle.prediction is not None:
                states += dynamic_obstacle.prediction.trajectory.state_list
            if states[0].time_step != 0:
                msg = f"Vehicle {vehicle_id} appears at time step {states[0].time_step}. Vehicles have to exist from the start."
                raise ValueError(msg)

            return TrajectoryVehicleModel(
                [_to_vehicle_state(state, parameters) for state in states]
            )

        if vehicle_id == EGO_ID:
            initial_state = self._ego_initial_state
        else:
            initial_state = self._dynamic_obstacles[vehicle_id].initial_state

        return CommonRoadVehicleModel(
            actor.dynamics_model,
            _to_vehicle_state(initial_state, parameters),
            self._dt,
            parameters,
        )

    def _observe(self) -> Observation:
        return Observation(
            dt=self._dt,
            road=self._lanelet_network_wrapper,
            vehicles=MappingProxyType(
                {
                    vehicle_id: vehicle.state
                    for vehicle_id, vehicle in self._vehicles.items()
                }
            ),
        )

    def _is_ego_on_a_lane(self) -> bool:
        """
        There is no road boundary at the end of the road and none to cross at the start.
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
            and (
                self._road_boundary_collision_object.collide(ego)
                or not self._is_ego_on_a_lane()
            ),
            goal_reached=criteria.goal_reached
            and ego.collide(self._goal_collision_object),
            standstill=criteria.standstill
            and self._vehicles[EGO_ID].state.v < STANDSTILL_VELOCITY,
        )
        if criteria.collision and collision_vehicle_id is not None:
            status.collision = True
            status.collision_vehicle_id = collision_vehicle_id

        return status


def _to_vehicle_state(state: State, parameters: VehicleParameters) -> VehicleState:
    return VehicleState(
        x=state.position[0],
        y=state.position[1],
        delta=0.0,
        v=state.velocity,
        theta=state.orientation,
        length=parameters.length,
        width=parameters.width,
    )


def _create_collision_object(shape: Rectangle) -> pycrcc.RectOBB:
    return pycrcc.RectOBB(
        shape.length / 2, shape.width / 2, shape.orientation, *shape.center
    )
