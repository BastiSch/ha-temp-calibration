# TempOffset

Calibrate the **offsets of room temperature sensors in Home Assistant** against a reference logger. A *TempPro*
data logger is placed next to one physical sensor after another; TempOffset compares the logger with the Home
Assistant history and computes one offset correction per physical sensor, even when Home Assistant only exposes
**combinations** (means) of several sensors.

Any numeric HA temperature sensor works. A typical case with cascaded means is a KNX installation integrated into
HA, where room values are computed as (nested) min/max or template sensors from several wall sensors.

![Example plot](docs/example_plot.png)

## Features

- Reads TempPro CSV exports (one or more) and Home Assistant history exports (one or more).
- Physical sensors ("positions") and HA entities are decoupled: an entity can be a single sensor, a weighted
  mean of several sensors, or **nested** combinations (a mean of a mean and another sensor).
- Solves all measurements jointly (least squares). If a combination contains a sensor that has its own entity, its
  real reading is used, so no "all spots have the same temperature" assumption is needed.
- Robust statistic (trimmed mean), settle/trim time around each move, DST-aware local times.
- Rerun support: feed the currently active offsets back in to get the new absolute offsets.
- Outputs `offsets.csv`, `segments.csv` and a pannable `plot.png` (width grows with the time span).

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip ...
python tempoffset.py --temppro examples/data/TempPro.csv --ha examples/data/history.csv \
    --assignment examples/data/Assignment.csv --sensors examples/data/sensors.csv --out out
```

The example data is synthetic, with known sensor errors (`examples/make_example.py`), and covers all three
mapping cases plus a DST switch, a sensor outage, a pause and duplicate rows. Expected result:

| position | offset | delta | identifiable |
|---|---|---|---|
| Room A | -0.4 | -0.400 | True |
| Room B north | -0.2 | -0.200 | True |
| Room B south | 0.3 | 0.301 | True |
| Zone C1 | -0.1 | -0.145 | True |
| Zone C2 | 0.3 | 0.257 | True |
| Zone C3 | -0.3 | -0.345 | True |

## Input files

All files may contain a UTF-8 BOM (even at the start of every line, as TempPro exports do). Local times use `--tz`
(default `Europe/Berlin`).

**TempPro log** (`--temppro`, one or more files; overlapping exports are merged)
```
Zeitstempel für Abtastfrequenz alle 1 Min.
Datum,Uhrzeit,Temperatur_Celsius,Relative_Luftfeuchtigkeit(%)
28.03.2026,8:00,20.9,45
```

**Home Assistant history** (`--ha`, one or more files): the CSV export of the history panel,
`entity_id,state,last_changed` (UTC). Non-numeric states such as `unavailable` interrupt the series.

**Assignment** (`--assignment`): the timeline of where the logger was. Each row marks the **end** of a segment that
started at the previous row. `START` or `-` mean "no segment" (start / pause).
```
28.03.2026,8:00,START
28.03.2026,16:00,Room A        <- logger at Room A from 8:00 to 16:00
29.03.2026,10:00,-             <- pause
```

**Sensors mapping** (`--sensors`): which physical sensors make up which HA entity, one line per component.
A component is a position name (as used in the assignment) or another entity (nesting). Weights are relative.
```
entity_id,component,weight
sensor.room_a,Room A,1
sensor.room_b_north,Room B north,1
sensor.room_b,Room B north,1          # room_b = mean(north, south)
sensor.room_b,Room B south,1
sensor.zone_c12,sensor.zone_c1,1      # nested: zone_c12 = mean(zone_c1, C2)
sensor.zone_c12,Zone C2,1
```
Entities not listed are only drawn in the plot (gray).

**Current offsets** (`--offsets`, optional): `position,offset`, the same format as the output `offsets.csv`.

## How it works

For every segment (logger at position *p*) and every entity containing *p*, each minute gives

```
y(t) = h_entity(t) − Σ w_c · h_c(t)  −  w_p · T_ref(t)   =   w_p · err_p
```

where the sum covers the other components that have their own HA reading. The trimmed mean of `y` gives one
equation per segment. All equations are solved together; `delta = −err` is the change to apply.

Example (`room_b = ½ north + ½ south`, logger at *south*): the north half is replaced by the actual reading of
`room_b_north`, so `y = room_b − ½·room_b_north − ½·T_ref = ½·err_south` and `delta_south = −2·y`. A real temperature
difference between north and south therefore does not distort the result.

Note: panel 2 of the plot and `segments.csv` show `y`, i.e. the error *scaled by the weight* (½ above). The
per-position result is in `offsets.csv`.

## Outputs (`--out`, default `out/`)

| file | content |
|---|---|
| `offsets.csv` | `offset` (rounded to `--step`, to configure), `delta`, `current_offset`, `new_offset`, `identifiable`, `n_equations` |
| `segments.csv` | one row per equation: window, point count, mean / median / trimmed mean / sd, residual |
| `plot.png` | 1: TempPro (black), all HA entities (gray), used entities highlighted per segment; 2: difference `y(t)` and corrected residual; 3: delta per position, one bar under each segment |

`identifiable = False` means the measurements cannot separate this position from others (e.g. it only appears in a
combination that was never measured with a known partner); its value is then a minimum-norm guess.

## Options

| option | default | meaning |
|---|---|---|
| `--settle` / `--trim-end` | `5min` | data skipped after a move / before the next move |
| `--trim` | `0.1` | trimmed-mean fraction per side |
| `--min-points` | `30` | minimum points per equation |
| `--shift` | `0` | move all positions by K (TempPro is the truth by default) |
| `--step` | `0.1` | rounding of `offset` |
| `--px-per-hour` / `--dpi` | `28` / `110` | plot size |
| `--show` / `--no-plot` | | interactive window / skip the plot (matplotlib is optional) |

## Convention and reruns

`corrected = raw + offset`. The HA history already contains the offsets that were active while it was recorded.
For a rerun, pass exactly those via `--offsets`. Passing a previous `offsets.csv` that was never configured
counts it twice.

## Your own data

`data/` and `out/` are git-ignored. Put your real exports e.g. in `data/` and pass the paths on the command line.

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && pytest
python examples/make_example.py      # regenerate the example data
```

Design notes: [docs/SPEC.md](docs/SPEC.md), code style: [docs/STYLE.md](docs/STYLE.md).

## License

[MIT](LICENSE)
