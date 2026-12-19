# simulator_drl

[日本語](README.md) | English

A traffic signal control simulator that runs PTV Vissim through its COM API and compares different control methods.

| Control method | `control_method` | Description |
| --- | --- | --- |
| Deep reinforcement learning | `drl` | Ape-X-based DQN (PyTorch). An agent at each intersection selects a signal phase. |
| Model predictive control | `mpc` | Optimizes a sequence of phases over a prediction horizon using the number of queued vehicles as the objective. |
| SCOOT | `scoot` | An implementation based on published literature. It estimates a cyclic arrival pattern from upstream detector counts and gradually adjusts splits, offsets, and cycle length. |
| Legacy SCOOT | `scoot_legacy` | Previous implementation. Adjusts splits and cycle length based on saturation and queue length; kept for comparison with past results. |

## Contents

- [Requirements](#requirements)
- [Setup](#setup)
- [Running the simulator](#running-the-simulator)
- [Configuration (`config.yaml`)](#configuration-configyaml)
- [Training and evaluating the DRL controller](#training-and-evaluating-the-drl-controller)
- [Output data](#output-data)
- [Layouts (road networks)](#layouts-road-networks)
- [Aggregating and visualizing results](#aggregating-and-visualizing-results)
- [Directory structure](#directory-structure)

## Requirements

- **Windows** (Linux and macOS are unsupported because the simulator uses Vissim and `pywin32` COM calls.)
- **PTV Vissim**, registered as the `Vissim.Vissim` COM server
- **Python 3.11**, specified in `.python-version` and installed automatically by uv when needed
- **GPU (optional):** CUDA is used automatically when available. PyTorch is installed from its CUDA 12.6 (`cu126`) package index.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for package management. If uv is not installed, install it from PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

From the repository root, install the dependencies. This creates `.venv/` and installs the packages specified by `pyproject.toml` and `uv.lock`.

```powershell
uv sync
```

Use the following commands to add or remove packages instead of `pip install`. Commit the updated `pyproject.toml` and `uv.lock` together.

```powershell
uv add <package-name>
uv remove <package-name>
```

## Running the simulator

Operation-specific error codes and their locations are listed in
[docs/todo/error-codes.md](docs/todo/error-codes.md). Runtime errors are also written to
`logs/simulator.log` with the source file and line number.

1. Set the control method, layout, inflow pattern, and other options in [config/config.yaml](config/config.yaml).
2. Run the command from the repository root. You do not need to activate the virtual environment.

```powershell
uv run main.py
```

Vissim starts and loads the selected layout. The simulator advances in increments of `simulation.time_step_seconds` seconds while controlling the signals.

- If it cannot connect to Vissim's COM server, it retries every 60 seconds.
- At startup, it advances the simulation by one second, sets all signals to red, and transfers signal control to Python before starting the controller.
- The number of simulations run per invocation depends on the control method.

| Control method | Simulations per invocation |
| --- | --- |
| `mpc` / `scoot` / `scoot_legacy` | One simulation, ending after `simulation.duration_seconds` seconds |
| `drl` (`test`) | One simulation |
| `drl` (`train`) | Reopens Vissim for each episode and repeats until the `controller.drl.stopping` condition is met |

## Configuration (`config.yaml`)

All settings are in [config/config.yaml](config/config.yaml). See the [English configuration guide](config/README.en.md) for details on each option, allowed values, how options are used in the code, and how output directories are selected ([日本語](config/README.md)).

The file has four top-level sections. The controller selected by `controller.type` determines which controller settings are used.

| Section | Contents |
| --- | --- |
| `experiment` | Layout, inflow pattern, and seed |
| `simulation` | Simulation duration, time step, parallelism, and runtime settings |
| `controller` | Controller selection and method-specific settings for DRL / MPC / SCOOT / Max-Pressure |
| `outputs` | Evaluation metrics to save |

Commonly changed settings include:

| Key | Description |
| --- | --- |
| `controller.type` | `drl` / `mpc` / `scoot` / `scoot_legacy` / `max_pressure` |
| `experiment.layout` | Layout directory name, e.g. `7-4-1`. The code searches for this name under `layout/`; do not include the group directory. |
| `experiment.inflow` | Inflow pattern name, e.g. `balanced_800` |
| `experiment.seed` | Vissim random seed (not used for DRL `train`) |
| `simulation.duration_seconds` | Duration of one simulation [s]. For a quick check, reduce this to around 200 seconds. |
| `controller.drl.mode` | `train` or `test` |
| `controller.drl.stopping.episodes` | Cumulative episode count at which training stops. Increase it to continue training. |

Some options, such as `simulation.red_steps` and `controller.drl.phases` during `train`, currently have no effect when changed. See [the configuration guide's notes](config/README.en.md#settings-that-currently-have-no-effect) for the full list.

## Training and evaluating the DRL controller

### Training (`mode: train`)

- One Q-network (master agent) is maintained for each intersection shape (number of roads and lanes). Agents at intersections with the same shape share it during training.
- Training data is saved under `data/drl/simulator_<N>/config_<N>/`. The `simulator_<N>` and `config_<N>` directories are selected based on the settings recorded in their `config.yaml` files.
- **Running with the same settings resumes training** by loading the model, optimizer, and episode count. To start over, delete the corresponding `config_<N>` directory or change the settings.
- `stopping.episodes` is the **cumulative** episode count. If the saved episode count already exceeds it, execution stops with a `ValueError`. Increase `stopping.episodes` to continue training.
- `layout_name` and `inflow_name` are not used to select the training directory. Therefore, **the same model is reused across layouts when the intersection shapes match**.
- Exploration rate ε is specified per intersection in `layout/<group>/<layout_name>/epsilons.csv` (row 1 corresponds to intersection 1). One row is assigned per episode, so each intersection trains with a range of ε values.
- Evaluation metrics (`data/performance_metrics`) are not saved during training.

### Evaluation (`mode: test`)

- Keep the same `controller.drl` settings used for training, change only `mode` to `test`, and run the simulator. It loads the trained model and runs one simulation.
- ε is set to 0 (always select the phase with the highest Q-value), and the seed is taken from `experiment.seed`.
- Results are saved under `data/performance_metrics`.

## Output data

`data/drl` and `data/performance_metrics` are excluded from Git.

### Evaluation metrics (`mpc` / `scoot` / DRL `test`)

```text
data/performance_metrics/<layout_name>/<inflow_name>/
└── simulator_<N>/                 # one directory per num_red_steps, simulation_time, time_step, and seed
    ├── config.yaml
    └── <control_method>/
        └── config_<N>/            # one directory per controller configuration
            ├── config.yaml
            └── intersection_<id>/
                ├── performance_metrics.csv   # time, queue_avg, queue_max, delay_*, speed_avg, outflow, phase, (reward)
                ├── calc_time.csv             # MPC / DRL only
                └── road_<order_id>/          # when road_scale_flg is true
```

If a directory with matching settings already exists, it is reused and its contents may be overwritten; otherwise, a new directory is created with the next number.

### DRL training data (`train`)

```text
data/drl/simulator_<N>/
├── config.yaml                    # time_step, num_red_steps
└── config_<N>/                    # per DRL configuration and intersection shape
    ├── config.yaml
    ├── model/       # q_net.pth, target_q_net.pth
    ├── optimizer/   # optimizer.pth
    ├── buffer/      # replay buffer
    └── session/     # session.csv (per-episode records), session.json, active_phases.csv, epsilon_record.csv
```

## Layouts (road networks)

Road networks are stored in `layout/<group>/<layout_name>/`. In `config.yaml`, specify only the `layout_name` (for example, `9-4-1-c-3-sb`). The [English layout guide](layout/README.en.md) describes naming conventions, layout contents (intersection count, turn ratios, right-turn bays, inflow patterns, and supported controllers), and the purpose of each file ([日本語](layout/README.md)).

| Group | Layouts | `mpc` / `scoot` / `max_pressure` | `drl` |
| --- | --- | --- | --- |
| `1-intersection/` | `1-4-1` | Yes | No |
| `7-intersections/` | `7-4-1`, `7-4-1-sb`, `7-4-1-nb` | Yes | Yes |
| `9-intersections/` | `9-4-1-c-1` to `9-4-1-c-7` (including `-sb` variants) | Yes | Yes |
| `legacy/` | Older formats (`1-4-2`, `4-4-*`, `9-3-1`, `9-4-1`, `9-4-2`, `9-5-1`, `16-4-*`, `20-4-*`). Not readable by the current code. | No | No |

## Aggregating and visualizing results

Scripts for aggregation and visualization are under [misc/analysis/](misc/analysis/). Configure the target layouts, control methods, metrics, and other options in each directory's `config.yaml`, then run a script. For example:

```powershell
uv run misc/analysis/performance_metric_box_plots/single/plot.py
```

- Scripts read `data/performance_metrics` (and `data/drl` for DRL training history) and write results to `data/analysis/<script_name>/`.
- Shared figure settings such as size, fonts, and line width are in [config/figure_config.yaml](config/figure_config.yaml).

| Scripts | Contents |
| --- | --- |
| `performance_metric_box_plots` / `_bar_plots` | Box and bar plots of evaluation metrics by controller |
| `performance_metric_stats` / `_ranking` | CSV files with metric statistics and rankings |
| `performance_metric_time_series_plots` | Metric time series by intersection, road, or lane |
| `performance_trajectory_plots` | Metric trajectories across multiple intersections |
| `reward_transition`, `reward_transition2`, `reward_stats` | DRL training reward trajectories and statistics |
| `phase_distribution`, `phase_outflow` | Selected phase distributions and outflow by phase |
| `calc_time_cdf_plots` | Cumulative distribution of computation times |
| `num_best_plots` | Number of runs in which each method performed best |
| `calc_inflows`, `multi_intersection_input_calculation` | Inflow traffic calculations |

## Directory structure

| Path | Contents |
| --- | --- |
| `main.py` | Entry point; creates `objects.vissim.Vissim` and calls `run()` |
| `config/` | Experiment settings (`config.yaml`; see [config/README.en.md](config/README.en.md)), configuration loading and output path selection (`config.py`), figure settings, and metadata for phases and turn ratios |
| `libs/` | Shared infrastructure (`Common`, `Object`, `Container`, `Executor`, `SharedResources`, etc.) |
| `objects/` | Simulation components (intersections, roads, links, signals, etc.) and controllers (DRL agent, MPC, SCOOT) |
| `objects/neural_networks/apex/` | DRL Q-network |
| `objects/buffers/` | Ape-X replay buffer |
| `layout/` | Vissim files and CSVs for each road network (see [layout/README.en.md](layout/README.en.md)) |
| `misc/analysis/` | Result aggregation and visualization scripts |
| `data/` | Simulation results and training data |
| `results/plots/` | Generated plots |
| `docs/` | Development notes (`todo/`: plans and work notes, `operations/`: operating procedures) |

For development workflow, including branching and commit conventions, see [CLAUDE.md](CLAUDE.md).
