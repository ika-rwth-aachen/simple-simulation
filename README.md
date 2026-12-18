# simple-simulation

<img src="https://github.com/ika-rwth-aachen/simple-simulation/blob/main/simple-simulation.svg?raw=True" width="400px" style="margin: 10px;">



Execute simulation runs defined by [simple-scenario](https://github.com/ika-rwth-aachen/simple-scenario) to efficiently develop scenario-based testing methods (e.g., selecting test scenarios or testing prototype automated driving systems).

# Examples

:bulb: *To recreate these videos use: `examples/generate_simulation_run_videos.py`.*

## Free driving test scenario

`examples/example_scenario0.json`

Test scenario:

<img src="assets/example_scenario0.gif">

Simulation run:

<img src="assets/example_scenario0_simulation_run.gif">

Result: `goal_reached`

## Deceleration test scenario

`examples/example_scenario1.json`

Test scenario:

<img src="assets/example_scenario1.gif">

Simulation run:

<img src="assets/example_scenario1_simulation_run.gif">

Result: `standstill`

## Cut-in test scenario

`examples/example_scenario2.json`

Test scenario:

<img src="assets/example_scenario2.gif">

Simulation run:

<img src="assets/example_scenario2_simulation_run.gif">

Result: `collision`

# Notice

> [!IMPORTANT]
> This repository is open-sourced and maintained by the [**Institute for Automotive Engineering (ika) at RWTH Aachen University**](https://www.ika.rwth-aachen.de/).
> We cover a wide variety of research topics within our [*Vehicle Intelligence & Automated Driving*](https://www.ika.rwth-aachen.de/en/competences/fields-of-research/vehicle-intelligence-automated-driving.html) domain.
> If you would like to learn more about how we can support your automated driving or robotics efforts, feel free to reach out to us!
> :email: ***opensource@ika.rwth-aachen.de***


# Install

To use or develop `simple-simulation`, you must first clone the repository.

```bash
$ git clone git@github.com:ika-rwth-aachen/simple-simulation.git
$ cd simple-simulation
```

It is recommended to use [uv](https://docs.astral.sh/uv/getting-started/installation/) for package management. If you do not want to use `uv`, please consult the [Without uv](#without-uv) section.

## With uv

Install requirements with

```bash
$ uv sync
```

To run a script, use

```bash
$ uv run /path/to/script.py
```

or directly use the python interpreter from the `.venv` folder in e.g. VSCode.

To run the tests, install the dev requirements with

```bash
$ uv sync --dev
```

and run the tests

```bash
$ uv run pytest
```

## Without uv

Install the project editable

```bash
$ python -m pip install -e .
```

To run the tests, first install pytest

```bash
$ python -m pip install pytest
```

and run

```bash
$ pytest
```

# Use

:bulb: You should first complete the [Installation](#install).

Simulate one scenario and look at the result:

```python
from simple_simulation import VideoFile, simulate

result = simulate(
    "examples/example_scenario1.json",
    recorder=VideoFile("results/example_scenario1.mp4"),
)

print(result.termination_reason)  # standstill
print(result.dhw_min, result.thw_min, result.ttc_min)

result.save("results")  # results/example_scenario1.json
result.plot("results/monitoring")
```

* The scenario is a file (*simple-scenario* or CommonRoad), a dict or a `Scenario`.
* `recorder` is optional. Use `LiveWindow()` instead of `VideoFile` to watch the run while it is simulated.
* A run ends with one of these reasons: `off_road`, `collision`, `timeout`, `goal_reached` or `standstill`.
* DHW, THW and TTC are measured from bumper to bumper.
* `result.ego_states` holds an `EgoState` for every time step: the state of the ego (`x`, `y`, `delta`, `v`, `theta`, `length`, `width`) and the `action` of its pilot. `result.save()` writes each of them as an object with these keys.
* `result.monitoring` holds what the pilot of each driven vehicle recorded, by vehicle id. `result.plot()` stores plots of it as `<vehicle_id>_<scenario_name>_<plot>.png`. Only the `highway_pilot` has plots, other pilots add none.

Simulate many scenarios, optionally in several processes:

```python
from pathlib import Path

from simple_simulation import simulate_batch

if __name__ == "__main__":  # Needed for more than one worker
    scenarios = sorted(Path("test/test_data/challenger_a").glob("*.json"))
    results = simulate_batch(scenarios, n_workers=4, video_dir="results/videos")
```

There is a complete example in `examples/closed_loop.py`. The terms used here and in the code are explained in the [glossary](GLOSSARY.md).

## Configuration

By default, the `highway_pilot` drives the ego and all object vehicles follow their trajectory from the scenario. Pass a file or a dict as `config` to change that. All keys are optional, unknown ones are an error.

```json
{
    "ego": {"pilot": "highway_pilot", "dynamics_model": "st"},
    "objects": {
        "default_pilot": "highway_pilot",
        "default_dynamics_model": "traj",
        "specific_objects": {
            "1": {"pilot": "highway_pilot", "dynamics_model": "ks"}
        }
    },
    "termination_criteria": {
        "off_road": true,
        "collision": true,
        "goal_reached": true,
        "standstill": false
    }
}
```

| Key | Values |
|---|---|
| `pilot` | `highway_pilot`, `dummy_pilot` (neither steers nor accelerates) |
| `dynamics_model` | `ks` (kinematic, default of the ego), `st` (with tire slip), `mb` (multi-body, slower), `traj` (trajectory of the scenario without a pilot, only for object vehicles) |
| `specific_objects` | Named by the `vehicle_id` in the scenario, an integer (written as a string in JSON, e.g. `"1"`) |
| `termination_criteria` | `true` or `false`. A run always ends when the scenario is over. |

## Migrate from 1.x

Version 2.0.0 follows 1.1.0. It changes the requirements, the way a run is started and configured, and the interface of the pilots.

### Requirements

* Python 3.12 or 3.13. Python 3.8 to 3.11 are no longer supported.
* `simple-scenario[commonroad]>=2.0.0` instead of `simple-scenario>=1.0.1`.
* CommonRoad 2024.3 (`commonroad-io==2024.3`, `commonroad-drivability-checker==2025.4.0`) and do-mpc 5 (`do-mpc>=5.1.2`). `asyncua`, `onnx` and `shapely==1.8.5.post1` are no longer installed.

### Run a simulation

* `simulate()` and `simulate_batch()` replace `SingleSimulationManager` and `MultiSimulationManager`. They return a `SimulationResult`, see [Use](#use).
* Scenario, recorder and number of workers are arguments now. Results are stored with `result.save()` and `result.plot()`.
* To step through a run yourself, create a `SimulationCore(scenario, configuration)`. One instance is one run, starting at time step 0: `reset()`, `observation_list` and `action_list` are gone. `core.observation` is the observation of the current time step, the first one right after creation. `core.step(actions)` takes the steering rate and acceleration of every driven vehicle by its id and returns nothing. The run is over when `core.termination_status.reason` is not `None`.
* A run that starts next to the road ends at time step 0 with `off_road`. An object vehicle that follows its trajectory has to exist from the start to the end of the run, otherwise the run raises a `ValueError`.

### Configuration

* The sections `scenario` and `simulation` are gone. `max_duration`, `real_time_factor`, `log_level` and `ego.id` had no effect and are gone, too. Unknown keys are an error.
* The dynamics model `cr` is called `ks`.
* Object vehicles in `specific_objects` are named by their `vehicle_id`, not by their CommonRoad id. Names that are not integers are an error.
* Termination reasons have no prefix anymore (`goal_reached` instead of `is_goal_reached`), and `timeout` cannot be switched off.

### Pilots

* Pilots get the parameters and the id of the vehicle they drive: `Pilot(dt, vehicle, vehicle_id)`. The id has no default. It is `EGO_ID` for the ego and the `vehicle_id` from the scenario for an object vehicle (type `VehicleId`, both in `simple_simulation.vehicle`).
* A pilot implements `step(observation)` and returns steering rate and acceleration. `predict()`, `state_list` and `action_list` are gone, recorded values are returned by the property `monitoring`. To plot them, a pilot overrides the static method `plot_monitoring(monitoring, directory, name)`, which `result.plot()` calls after the run. By default it plots nothing.
* The observation is an immutable `Observation` (in `simple_simulation.observation`) instead of a nested dict:

  | 1.x | 2.0.0 |
  |---|---|
  | `observation["general"]["dt"]` | `observation.dt` |
  | `observation["road"]["lanelet_map"]` | `observation.road`, a `LaneletNetworkWrapper` of simple-scenario around the lanelet network |
  | `observation["dynamic_objects"]["ego"]["x"]` | `observation.vehicles[EGO_ID].x` |

  `observation.vehicles` maps the id of every vehicle, including the driven one, to its `VehicleState` (in `simple_simulation.vehicle`) with `x`, `y` (the center of the vehicle), `delta`, `v`, `theta`, `length` and `width`. It moved there from `simple_simulation.simulation_core.vehicle_state`.

  ```python
  from simple_simulation.observation import Observation
  from simple_simulation.pilots import Pilot


  class SlowDown(Pilot):
      def step(self, observation: Observation) -> tuple[float, float]:
          vehicle = observation.vehicles[self._vehicle_id]
          return 0.0, (-1.0 if vehicle.v > 10.0 else 0.0)
  ```
* A new pilot is added to `PILOTS` in `pilots/__init__.py` to be selectable in the configuration.

### Results and driving behaviour

Results of 2.0.0 differ from those of 1.x:

* DHW, THW and TTC were measured between the vehicle centers before. They are measured from bumper to bumper now and are therefore smaller.
* The MPC controller keeps a safety distance of 3.0 m and a time gap of 1.6 s, like the `highway_pilot`. Before, it swapped them (1.6 m and 3.0 s).
* The `highway_pilot` waits five seconds between lane changes. Before, it waited only half as long.
* Vehicles have the dimensions and dynamics of their type in the scenario. Before, every vehicle was a medium one.

# Dev

The `simple_simulation` package consists of the following modules:

* `run.py`: The simulation loop, `simulate()` and `simulate_batch()`.
* `configuration.py`: Reads and checks the configuration.
* `result.py`: The result of a run.
* `simulation_core/`: Moves the vehicles from one time step to the next and decides when a run ends, using [CommonRoad vehicle models](https://gitlab.lrz.de/tum-cps/commonroad-vehicle-models).
* `observation.py`: What a pilot gets to see at one time step.
* `traffic_situation.py`: The vehicles around one vehicle and the distances to them.
* `vehicle.py`: The ids of the vehicles (`VehicleId`, `EGO_ID`), their states and the dimensions and dynamics parameters of the vehicle types.
* `pilots/`: A pilot decides on steering rate and acceleration of exactly one vehicle. The `highway_pilot` combines adaptive cruise control (`acc.py`), emergency braking (`aeb.py`), `lane_change.py` and `lane_keeping.py` with a model predictive controller. Its logic is roughly based on that of the [l3pilot-aeb-adf](https://github.com/l3pilot/l3pilot-aeb-adf), its plots are in `highway_pilot_plots.py`.
* `recording/`: Shows or stores a run.

To add a pilot, write a subclass of `Pilot` and add it to `PILOTS` in `pilots/__init__.py`. To add an output, write a subclass of `Recorder`.

The tests compare every run with the references in `test/test_data/regression/`. If you change the driving behaviour on purpose, update them with `python -m test.regression` and check the difference.

# Acknowledgements

This package is developed as part of the [Hi-Drive project](https://www.hi-drive.eu).

<!-- <img src="https://raw.githubusercontent.com/ika-rwth-aachen/simple-simulation/refs/heads/main/assets/Hi_Drive_Logo_Claim_rgb.svg" style="width:2in" /> -->
<img src="assets/Hi_Drive_Logo_Claim_rgb.svg" style="width:2in" />

The research leading to these results has received funding from the European Union’s Horizon 2020 research and innovation programme under grant agreement No 101006664.
The sole responsibility of this publication lies with the authors.
The authors would like to thank all partners within the Hi-Drive project (hi-drive.eu) for their cooperation and valuable contribution.

<!-- <img src="https://raw.githubusercontent.com/ika-rwth-aachen/simple-simulation/refs/heads/main/assets/funded_by_eu.svg" style="width:4in" /> -->
<img src="assets/funded_by_eu.svg" style="width:4in" />

Additional development is done within the [SYNERGIES project](https://synergies-ccam.eu/).

<img src="assets/synergies.svg" style="width:4in" />