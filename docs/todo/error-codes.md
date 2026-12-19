# Simulator error codes

Failures wrapped by `coded_call` raise `SimulatorError`. The first line includes
a stable code, for example `[VIS-005] Vissim failed while running to 120`. The
original exception remains available as `__cause__`. Background task failures
keep their original exception type for compatibility, while their logs include
`ASYNC-*` codes. Coded errors and background failures are written to
`logs/simulator.log` with their traceback. Search the log for a code to find
all occurrences of the same failure class.

| Code | Failure location |
| --- | --- |
| `CFG-001` | Reading `config/config.yaml` |
| `CFG-002` | Parsing or normalizing YAML configuration |
| `CFG-003` | Finding the selected layout directory |
| `CFG-004` | Reading a layout CSV |
| `CFG-005` | Reading layout or phase metadata CSVs |
| `CFG-006` | Missing required configuration sections or unsupported control method |
| `CFG-007` | Invalid DRL phase probability configuration |
| `VIS-001` | Connecting to the Vissim COM interface |
| `VIS-002` | Loading the Vissim network (`.inpx`) |
| `VIS-003` | Loading the Vissim layout (`.layx`) |
| `VIS-004` | Setting Vissim run or evaluation parameters |
| `VIS-005` | Running Vissim until the requested simulation time |
| `VIS-006` | Applying a signal state |
| `VIS-007` | Reading Vissim attributes or collections |
| `VIS-008` | Writing a Vissim attribute |
| `VIS-009` | Looking up a Vissim object |
| `VIS-010` | Activating the Vissim/network runtime |
| `NET-001` | Building and validating the road/signal network |
| `NET-002` | Applying inflows and turn ratios to Vissim |
| `SIM-001` | Initializing simulation parameters |
| `SIM-002` | Advancing a simulation step |
| `SIM-003` | Saving simulation metrics or DRL session data |
| `CTL-001` | Ape-X DRL episode |
| `CTL-002` | MPC episode |
| `CTL-003` | Behavior cloning episode |
| `CTL-004` | SCOOT episode |
| `CTL-005` | Legacy SCOOT episode |
| `CTL-006` | Max-pressure episode |
| `ASYNC-001` | Executing a background task |
| `ASYNC-002` | Waiting for or shutting down background tasks |
| `ASYNC-003` | Submitting a background task |
| `LIFE-001` | Stopping the configuration file watcher |
| `LIFE-002` | Stopping the configuration observer |
| `LIFE-003` | Starting the configuration observer |
| `LIFE-004` | Starting the layout file watcher |
| `IO-001` | Reading other simulator data files |
| `IO-002` | Writing other simulator data files |

When an error is raised inside a more specific coded operation, the specific
code is preserved as it propagates. New operation boundaries should use a new
code when the caller needs to distinguish that failure from existing codes.
