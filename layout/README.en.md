# Layouts (road networks)

This directory contains road networks used by the simulator. Each layout has its own directory containing a Vissim network and CSV files that let the code work with it.

[日本語](README.md) | English

## Usage

Set only the layout **directory name** in `experiment.layout` in [config/config.yaml](../config/config.yaml). Do not include its group directory.

```yaml
experiment:
  layout: 9-4-1-c-3-sb       # uses layout/9-intersections/9-4-1-c-3-sb/
  inflow: balanced_800       # uses link_input_tags/balanced_800.csv in that layout
```

The code searches under `layout/` for a directory named by `layout_name` that contains `roads.csv` ([libs/layout.py](../libs/layout.py)). Keep layout names unique across `layout/`. Result paths (`data/performance_metrics/<layout_name>/`) also use only the directory name, so moving a layout to another group does not change access to its existing results.

## Directory structure

```text
layout/
├── README.md               Japanese guide
├── README.en.md            This English guide
├── 1-intersection/         One intersection
│   └── 1-4-1/
├── 7-intersections/        Seven intersections with varying turn ratios
│   ├── 7-4-1/
│   ├── 7-4-1-sb/
│   └── 7-4-1-nb/
├── 9-intersections/        Nine intersections; same turn ratio at each, 7 ratios × 2 branch variants
│   ├── 9-4-1-c-1/
│   ├── 9-4-1-c-1-sb/
│   └── …
└── legacy/                 Old formats, unreadable by current code (see below)
    ├── 1-4-2/
    └── …
```

Contents of one layout:

```text
9-4-1-c-3-sb/
├── vissim/                           Vissim files (edit in Vissim; do not edit by hand)
│   ├── network.inpx                  Network: roads, signals, vehicle generation, etc.
│   ├── network.layx                  Vissim visual layout
│   ├── network.sig                   Signal controller settings referenced by network.inpx
│   └── network.inp0                  Backup created by Vissim
├── roads.csv                         Roads: id, max_speed [km/h], type
├── road_link_tags.csv                Road-to-Vissim-link mapping (main = before branch; right = right-turn branch)
├── intersections.csv                 Intersections: id, num_roads
├── intersection_road_tags.csv        Intersection-to-road mapping (input/output type and order within intersection)
├── intersection_turn_ratio_tags.csv  Turn-ratio template ID for each incoming road
├── link_input_tags/                  Inflow patterns; one file per pattern, named by inflow
│   ├── balanced_800.csv              Traffic volume per input link: link_id, input_volume [veh/h]
│   └── …
└── epsilons.csv                      DRL exploration rate ε per intersection (required only for DRL; row 1 is intersection 1)
```

Running Vissim creates files such as `network_001.err` and `network.results/` in `vissim/`. These are ignored by Git and can be removed with [misc/clean/utils.py](../misc/clean/utils.py).

Phase definitions by intersection shape are in [config/meta/phases/](../config/meta/phases/), and turn-ratio templates are in [config/meta/turn_ratio/](../config/meta/turn_ratio/). These are shared by all layouts.

## Naming convention

```text
<intersection_count>-<roads_per_intersection>-<road_type>[-c-<turn_ratio_ID>][-sb | -nb]
```

| Part | Meaning |
| --- | --- |
| Intersection count | Number of intersections in the network. |
| Roads per intersection | 3: three-way; 4: four-way; 5: five-way. |
| Road type | `type` in `roads.csv`, as described below. |
| `c-<ID>` | ID of the turn-ratio template used at every intersection (see below). |
| `-sb` | Short branch: 30 m right-turn branch instead of the usual 50 m. |
| `-nb` | No branch: no right-turn branch. |

Road types (lane configuration and movement assignment; SCOOT supports four-way intersections only):

| Type | Before branch | After branch | Movements |
| --- | --- | --- | --- |
| 1 | 1 lane | 2 lanes | Left lane: left and through; right lane: right. |
| 2 | 2 lanes | 3 lanes | Left lane: left and through; center lane: through; right lane: right. |
| 3 | No branch | — | — |

Four-way turn-ratio templates ([turn_ratio_4.csv](../config/meta/turn_ratio/turn_ratio_4.csv); left : through : right):

| ID | Ratio | Meaning |
| --- | --- | --- |
| 1 | 1 : 1 : 1 | Even split. |
| 2 | 3 : 1 : 1 | More left turns. |
| 3 | 1 : 3 : 1 | More through traffic. |
| 4 | 1 : 1 : 3 | More right turns. |
| 5 | 1 : 3 : 3 | Fewer left turns. |
| 6 | 3 : 1 : 3 | Less through traffic. |
| 7 | 3 : 3 : 1 | Fewer right turns. |

## Available layouts

All current supported layouts use four-way intersections with a 60 km/h speed limit.

| Layout | Intersections | Roads | Road type | Right-turn branch | Turn ratio | Inflow patterns | `mpc` / `scoot` / `max_pressure` | `drl` |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| [1-4-1](1-intersection/1-4-1/) | 1 | 8 | 1 | Yes | 2 (more left turns) | A | Yes | No (`epsilons.csv` absent) |
| [7-4-1](7-intersections/7-4-1/) | 7 | 56 | 1 | Yes | Template `i` at intersection `i` (1–7) | A, B, `unbalanced` | Yes | Yes |
| [7-4-1-sb](7-intersections/7-4-1-sb/) | 7 | 56 | 1 | Short (30 m) | Same as above | A, B, `unbalanced` | Yes | Yes |
| [7-4-1-nb](7-intersections/7-4-1-nb/) | 7 | 56 | 3 | No | Same as above | `balanced_400`, A, B, `unbalanced` | Yes | Yes |
| [9-4-1-c-&lt;ID&gt;](9-intersections/) (ID 1–7) | 9 | 72 | 1 | Yes | ID used at all intersections | A, B, C | Yes | Yes |
| [9-4-1-c-&lt;ID&gt;-sb](9-intersections/) (ID 1–7) | 9 | 72 | 1 | Short (30 m) | ID used at all intersections | A, B, C | Yes | Yes |

Inflow patterns are files under `link_input_tags/`. Values are traffic volumes per input link [veh/h]. Seven-intersection layouts have 28 input links; nine-intersection layouts have 12.

| Group | Pattern | Description |
| --- | --- | --- |
| A | `balanced_500`, `balanced_600`, `balanced_700`, `balanced_800` | Equal volume on every input link; the number is the volume. |
| B | `main-minor` | Half the links carry 900 and half carry 500. |
| C | `unbalanced_1`–`unbalanced_5` | Link volumes vary from 500 to 900; the distribution differs by pattern (nine-intersection layouts only). |
| — | `unbalanced` (seven-intersection layouts only) | Half the links carry 900 and half 500, but the selected links differ from `main-minor`. |
| — | `balanced_400` | Every input link carries 400 (`7-4-1-nb` only). |

## Legacy layouts (`legacy/`)

These layouts are retained in their old format. They have only one `link_input_tags.csv` instead of a `link_input_tags/` directory, so selecting one as `layout_name` raises `FileNotFoundError`. Most also lack the `type` column in `roads.csv`. To use one, create `link_input_tags/<inflow_name>.csv`, add any missing columns, then move it out of `legacy/` into a supported group.

| Layout | Intersections | Roads | Turn-ratio templates | `roads.csv` `type` |
| --- | ---: | --- | --- | --- |
| [1-4-2](legacy/1-4-2/) | 1 | 4 (four-way) | 1 | No |
| [4-4-1](legacy/4-4-1/), [4-4-2](legacy/4-4-2/) | 4 | 4 | 1–4 | No |
| [9-3-1](legacy/9-3-1/) | 9 | 3 (three-way) | 1–3 | No |
| [9-4-1](legacy/9-4-1/) | 9 | 4 | 1–7 | Yes |
| [9-4-2](legacy/9-4-2/) | 9 | 4 | 1–3, 5–7, 11 | Yes |
| [9-5-1](legacy/9-5-1/) | 9 | 5 (five-way) | 1–3, 6, 7, 9, 10, 14, 15 in [turn_ratio_5.csv](../config/meta/turn_ratio/turn_ratio_5.csv) | No |
| [16-4-1](legacy/16-4-1/), [16-4-2](legacy/16-4-2/) | 16 | 4 | 1 | No |
| [20-4-1](legacy/20-4-1/) | 20 | 4 | 1 | No |
| [20-4-2](legacy/20-4-2/) | 20 | 4 | 3 | No |

The `network.inpx` for `9-5-1` references a missing `5_fork_network1.sig` in addition to `network.sig`.

## Adding a layout

1. Under a group named `<intersection_count>-intersections/` (create it if needed), create a uniquely named directory following the naming convention.
2. Put Vissim files in `vissim/` and CSV files at the layout root, as shown in the directory structure above.
3. Add a row to the [available layouts](#available-layouts) table in this guide and its Japanese counterpart.
