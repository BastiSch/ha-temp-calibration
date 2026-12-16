# TempOffset – Specification

Design specification of `tempoffset.py` (single module + CLI). Python 3.13, pandas, numpy, matplotlib (optional).

## Goal
A TempPro logger (reference) was placed next to physical temperature sensors ("positions") one after another.
Compute per position an offset correction so the HA readings match TempPro.
HA entities are either single positions or (nested) weighted combinations of positions.
Convention: `corrected = raw + offset`. HA values already include currently configured offsets.

## Input formats (all files may have a UTF-8 BOM at the start of EVERY line -> strip `\ufeff` everywhere)

### TempPro log (`--temppro`, 1..n files)
```
Zeitstempel für Abtastfrequenz alle 1 Min.          <- preamble line, skip
Datum,Uhrzeit,Temperatur_Celsius,Relative_Luftfeuchtigkeit(%)
28.03.2026,6:00,-,-                                 <- '-' = missing -> drop
28.03.2026,8:00,20.9,45
```
Local time (`--tz`, default `Europe/Berlin`, DST-aware; ambiguous/nonexistent times -> NaT, drop). Convert to UTC.
Several files = cumulative exports of the same device: concat, sort, drop duplicate timestamps (keep first);
warn (`warnings.warn`) if duplicates disagree by > 0.05 K.

### HA history (`--ha`, 1..n files)
`entity_id,state,last_changed` ; `last_changed` ISO8601 UTC (e.g. `2026-03-28T07:00:50.061Z`, mixed precision).
State is a step function (value valid until next change). Non-numeric states (`unknown`, `unavailable`) -> NaN,
and they DO interrupt the step function (NaN is forward-filled too, not skipped). Duplicate (entity_id, time) rows
exist -> keep last. Older rows may be hourly statistics means (non-0.1 values) – treat the same way.

### Assignment (`--assignment`, timeline)
No header, columns `date,time,label`, e.g.
```
28.03.2026,8:00,START
28.03.2026,16:00,Room A
```
Each row marks the END of a segment that started at the previous row's time; label = position name.
Labels `START` or `-` (case-insensitive) mean "no segment" (start / pause). Lines starting with `#` and blank lines
are ignored. Times local (`--tz`). Must be strictly ascending, else ValueError. The same position may occur several times.

### Sensors mapping (`--sensors`)
Header `entity_id,component,weight`; `#` comment lines ignored; one line per component.
`component` is a position name OR another entity_id (nested). Weights normalized per entity.
Cycle -> ValueError. Example: `examples/data/sensors.csv`.
Definitions: a component "has a reading" if it is an entity_id listed in the HA data, or a position for which a
"proxy" entity exists (an entity whose definition is exactly that single position). Entities not in sensors.csv
are ignored for computation (plot only).

### Current offsets (`--offsets`, optional)
`position,offset` (same format as the output `offsets.csv`, extra columns ignored). Missing positions -> 0.

## Method
1. Segment window: `[start + settle, end - trim_end)` with `--settle` default 5 min, `--trim-end` default 5 min.
   Grid = TempPro 1-min timestamps inside window. HA entity values forward-filled onto grid (as-of, last state at or
   before t). Drop grid points with NaN.
2. Equations: for a segment at position p and each mapped entity e:
   - Use e only if p is contained in e's full expansion AND no direct component c of e that has a reading
     contains p (then the tighter equation of c / its proxy is used instead). This includes c == p when p has a
     proxy entity other than e: e.g. `b_north = North; b = ½ North + ½ South` -> in a North segment only `b_north` is
     used (flat and nested notation `b = ½ b_north + ½ South` must give identical equations). In a South segment, `b`
     is used with North substituted by the reading of its proxy `b_north` (exact, homogeneity=False).
   - Expand e into: known terms (direct components with a reading not containing p -> substitute their HA reading,
     weight w_c), and unknown positions (p itself, plus positions reached by expanding components without reading;
     weights multiplied through nesting).
   - Per grid point: `y(t) = h_e(t) - Σ_known w_c·h_c(t) - Σ_unknown w_q·T_ref(t)`; model `y = Σ_unknown w_q·err_q`.
     Unknowns other than p imply a homogeneity assumption (T_q ≈ T_p) -> flag `homogeneity=True`.
   - Statistic: `trim` (default 0.1 = 10 % each side) trimmed mean of y; also report n, mean, median, sd.
     (Median is not default because 0.1 K quantization biases it.) Equations with n < `--min-points` (default 30)
     are dropped with a warning.
3. Solve all equations jointly with least squares (`numpy.linalg.lstsq`, min-norm). err per position;
   `delta = -err + shift` (`--shift` K, default 0: TempPro is truth; shift moves all positions equally).
   Position p is identifiable iff the unit vector e_p lies in the row space of A (tol 1e-9).
   Residual per equation reported.
4. `new_offset = current_offset + delta`; `offset` = new_offset rounded to `--step` (default 0.1).

## Outputs (`--out`, default `out/`)
- `offsets.csv`: `position,offset,delta,delta_rounded,current_offset,new_offset,identifiable,n_equations`
  (`offset` first so the file can be fed back via `--offsets`). Floats rounded to 3 decimals, `offset`/`delta_rounded` to step.
- `segments.csv`: one row per equation: `segment,position,entity,start,end,n,mean,median,trimmed_mean,sd,homogeneity,residual`
  (start/end local time strings).
- `plot.png`: 3 panels. Size: width = max(16 in, span_h · `--px-per-hour` (28) / `--dpi` (110) + legend margin),
  capped at ~30000 px (warning); height grows when panel 1/2 legends exceed ~12 entries; bar chart spans the full width. matplotlib is optional (imported inside plot); `--no-plot` skips the plot,
  missing matplotlib -> warning, CSVs still written.
  1. Temperature: all HA numeric entities as thin light-gray step lines; TempPro in one strong color (black);
     each segment shaded (axvspan, per-segment color, position label at top); entities used for that segment drawn in
     the segment color within the segment window. x-limits = timeline span ± 2 h.
  2. Difference (shares x with 1): per equation `y(t)` in segment color plus a horizontal line at its trimmed mean,
     and the corrected residual `y(t) + Σ w_q·delta_q` dotted (should be ~0 / ~shift).
  3. Bar chart of `delta` per position on the shared time axis: one bar per segment spanning the segment (same color,
     timeline order), labeled with position and value, hatched if not identifiable. Positions without a segment in
     this run (only from `--offsets`) are not drawn.
- Console: summary table of offsets.csv.
- `--show`: open interactive matplotlib window (zoom/pan) after saving.

## Public API (tests rely on these names/signatures)
```python
read_temppro(paths: list[Path], tz: str = "Europe/Berlin") -> pd.Series          # UTC DatetimeIndex, float, name "temppro"
read_ha(paths: list[Path]) -> dict[str, pd.Series]                                 # entity -> UTC-indexed float Series (sorted, unique index, may contain NaN)
read_assignment(path: Path, tz: str = "Europe/Berlin") -> pd.DataFrame             # columns: position, start, end (UTC Timestamps), in order
read_sensors(path: Path) -> dict[str, dict[str, float]]                            # entity -> {component: normalized weight}; raises ValueError on cycles
read_offsets(path: Path | None) -> dict[str, float]
expand(entity: str, sensors: dict) -> dict[str, float]                             # full expansion entity -> {position: weight}
build_equations(ref, ha, segments, sensors, settle="5min", trim_end="5min", trim=0.1, min_points=30) -> list[Equation]
solve(equations, current=None, shift=0.0, step=0.1) -> pd.DataFrame               # offsets.csv content, index-free, sorted by position
main(argv: list[str] | None = None) -> int
```
`Equation` = dataclass with at least: `segment: int, position: str, entity: str, start, end, y: pd.Series,
weights: dict[str, float]` (unknown positions -> weight), `homogeneity: bool`, `value: float` (trimmed mean),
plus `n, mean, median, sd`.
