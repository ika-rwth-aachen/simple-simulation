# simple-simulation

Closed-loop simulation of highway scenarios that were described with simple-scenario.

## Language

### Who moves

**Actor**:
What makes one vehicle move: either a **Pilot** together with a **Dynamics model**, or the trajectory recorded in the scenario.
_Avoid_: Agent, dynamic object

**Ego**:
The vehicle under test. It is always driven by a **Pilot**.
_Avoid_: Subject vehicle, host

**Object vehicle**:
Any other vehicle of the scenario, named by its vehicle id in the scenario.
_Avoid_: Obstacle, other

**Pilot**:
Decides on steering rate and acceleration for exactly one vehicle, based on an **Observation**.
_Avoid_: Driver, controller, agent

**Dynamics model**:
Turns steering rate and acceleration into the next vehicle state.
_Avoid_: Simulator, physics

**Observation**:
What a **Pilot** gets to see at one time step: the road and the state of all vehicles.

### What happens

**Run**:
One simulation of one scenario, from its start until a **Termination reason** applies.
_Avoid_: Job, episode

**Termination reason**:
Why a **Run** ended: off_road, collision, timeout, goal_reached or standstill. If several apply at once, the first in this order counts.
_Avoid_: Status, result
