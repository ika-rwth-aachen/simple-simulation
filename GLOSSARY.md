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
Any other vehicle of the scenario.
_Avoid_: Obstacle, other

**Vehicle id**:
How configuration, **Observation** and results name a vehicle: `ego` for the **Ego**, the integer vehicle id from the scenario for an **Object vehicle**.
_Avoid_: Ego id, CommonRoad id, obstacle id

**Pilot**:
Decides on steering rate and acceleration for exactly one vehicle, based on an **Observation**.
_Avoid_: Driver, controller, agent

**Dynamics model**:
Turns steering rate and acceleration into the next vehicle state.
_Avoid_: Simulator, physics

**Observation**:
What a **Pilot** gets to see at one time step: the length of the time step, the road and the **Vehicle state** of all vehicles.
_Avoid_: Dynamic objects

**Vehicle state**:
What can be observed of a vehicle at one time step: **Position**, steering angle, velocity, heading and dimensions.

**Position**:
Where the center of a vehicle is. Scenario, **Observation** and results all use it.
_Avoid_: Reference point, rear axle

### Who is around

**Traffic situation**:
The **Neighbours** of one vehicle and the distances to them, derived from an **Observation**.
_Avoid_: Environment model, perception

**Neighbour**:
The closest vehicle in one direction: ahead or behind, on the same or an adjacent lane.
_Avoid_: Surrounding vehicle

**Lead**:
The **Neighbour** ahead on the same lane.
_Avoid_: Front vehicle, predecessor

**Gap**:
The distance to a **Neighbour** along the road, from bumper to bumper.

**DHW** (distance headway):
The **Gap** to the **Lead**, 0 in a collision.

**THW** (time headway):
The time a vehicle needs to cover the **Gap** to its **Lead**.
_Avoid_: Timegap, except for the set value of a controller

**TTC** (time to collision):
The time until a vehicle hits its **Lead** if both keep their velocities.

### What a pilot does

**Timegap control**:
Keeping a set **THW** to the **Lead**. Its counterpart is velocity control, which ignores the **Lead**.

**Emergency braking** (AEB):
Braking in two stages when a collision with the **Lead** is close. It overrules all other functions.

**Lane change**:
Moving from the center of one lane to the center of an adjacent one, on a path that is planned once at the start.
_Avoid_: Overtaking, cut-in

### What happens

**Run**:
One simulation of one scenario, from its start until a **Termination reason** applies.
_Avoid_: Job, episode

**Termination reason**:
Why a **Run** ended: off_road, collision, timeout, goal_reached or standstill. If several apply at once, the first in this order counts.
_Avoid_: Status, result
