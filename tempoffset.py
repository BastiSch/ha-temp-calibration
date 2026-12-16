"""Compute per-position temperature offsets for Home Assistant sensors from a TempPro reference logger.

Usage:
    python tempoffset.py --temppro examples/data/TempPro.csv --ha examples/data/history.csv \
        --assignment examples/data/Assignment.csv --sensors examples/data/sensors.csv [--offsets current.csv] --out out

Convention: corrected = raw + offset. --offsets must be the offsets that were active while the HA data was
recorded (a previous offsets.csv only after its `offset` column was actually configured), otherwise they count twice.
plot.png grows in width with the timeline (--px-per-hour, --dpi) so long runs can be panned in an image viewer.
matplotlib is only needed for plot.png; without it (or with --no-plot) only the CSVs are written.
"""

import argparse
import importlib.util
import io
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BOM = "\ufeff"
NO_SEGMENT = {"start", "-"}
LOCAL_FMT = "%d.%m.%Y %H:%M"
REF_COLOR = "black"
HA_COLOR = "0.8"
SEG_COLORS = [f"C{i}" for i in range(10)]  # matplotlib default cycle (tab10)
BASE_SIZE = (16, 12)
LEGEND_IN = 4
MAX_PX = 30000
SEG_LABEL = {"ha": "center", "va": "top", "fontsize": 10, "fontweight": "bold"}
ENTITY_LABEL = {"ha": "center", "va": "top", "fontsize": 8}
DUPLICATE_TOL = 0.05
IDENT_TOL = 1e-9
CSV_ENCODING = "utf-8-sig"
OFFSET_COLS = ["position", "offset", "delta", "delta_rounded", "current_offset", "new_offset", "identifiable"]
OFFSET_COLS += ["n_equations"]
SEGMENT_COLS = ["segment", "position", "entity", "start", "end", "n", "mean", "median", "trimmed_mean", "sd"]
SEGMENT_COLS += ["homogeneity", "residual"]


@dataclass
class Equation:
    segment: int
    position: str
    entity: str
    start: pd.Timestamp
    end: pd.Timestamp
    y: pd.Series
    weights: dict[str, float]
    homogeneity: bool
    value: float

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def mean(self) -> float:
        return float(self.y.mean())

    @property
    def median(self) -> float:
        return float(self.y.median())

    @property
    def sd(self) -> float:
        return float(self.y.std())


# --- readers ---
def _lines(path: Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8").replace(BOM, "")
    return [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _csv(lines: list[str], **kwargs) -> pd.DataFrame:
    return pd.read_csv(io.StringIO("\n".join(lines)), skipinitialspace=True, **kwargs)


def _to_utc(local: pd.Series, tz: str) -> pd.DatetimeIndex:
    # DST: repeated (ambiguous) and skipped (nonexistent) local times become NaT
    idx = pd.DatetimeIndex(pd.to_datetime(local, format=LOCAL_FMT, errors="coerce"))
    return idx.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")


def read_temppro(paths: list[Path], tz: str = "Europe/Berlin") -> pd.Series:
    """Read TempPro exports into one UTC-indexed temperature series."""
    parts = []
    for path in paths:
        lines = _lines(path)
        header = next((i for i, line in enumerate(lines) if line.startswith("Datum")), None)
        if header is None:
            raise ValueError(f"no 'Datum' header line in TempPro file: {path}")
        df = _csv(lines[header:], na_values=["-"])
        values = pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy(float)
        parts.append(pd.Series(values, index=_to_utc(df.iloc[:, 0] + " " + df.iloc[:, 1], tz)))
    ref = pd.concat(parts).dropna()
    ref = ref[ref.index.notna()].sort_index(kind="stable")
    groups = ref.groupby(level=0)
    bad = (groups.max() - groups.min()) > DUPLICATE_TOL
    if bad.any():
        warnings.warn(f"TempPro duplicates disagree by > {DUPLICATE_TOL} K at {bad.sum()} timestamps", stacklevel=2)
    return ref[~ref.index.duplicated(keep="first")].rename("temppro")


def read_ha(paths: list[Path]) -> dict[str, pd.Series]:
    """Read HA history CSVs into entity -> UTC-indexed step series (non-numeric states as NaN)."""
    df = pd.concat([_csv(_lines(path)) for path in paths], ignore_index=True)
    df = (
        df.assign(
            entity_id=df["entity_id"].astype(str).str.strip(),
            state=pd.to_numeric(df["state"], errors="coerce"),
            last_changed=pd.to_datetime(df["last_changed"], utc=True, format="ISO8601"),
        )
        .sort_values(["entity_id", "last_changed"], kind="stable")
        .drop_duplicates(["entity_id", "last_changed"], keep="last")
    )
    return {str(e): g.set_index("last_changed")["state"].rename(str(e)) for e, g in df.groupby("entity_id")}


def read_assignment(path: Path, tz: str = "Europe/Berlin") -> pd.DataFrame:
    """Read the assignment timeline into segments (position, start, end in UTC)."""
    df = _csv(_lines(path), header=None, names=["date", "time", "label"], dtype=str)
    local = df["date"].str.strip() + " " + df["time"].str.strip()
    t = pd.Series(_to_utc(local, tz))
    if t.isna().any():
        raise ValueError(f"invalid or ambiguous time in assignment {path}: {list(local[t.isna().to_numpy()])}")
    if not (t.diff().iloc[1:] > pd.Timedelta(0)).all():
        raise ValueError(f"assignment times not strictly ascending: {path}")
    label = df["label"].str.strip()
    seg = pd.DataFrame({"position": label, "start": t.shift(), "end": t})
    keep = ~label.str.lower().isin(NO_SEGMENT) & seg["start"].notna()
    return seg[keep].reset_index(drop=True)


def read_sensors(path: Path) -> dict[str, dict[str, float]]:
    """Read the sensors mapping as entity -> {component: normalized weight}."""
    df = _csv(_lines(path), dtype={"entity_id": str, "component": str})
    df = df.assign(entity_id=df["entity_id"].str.strip(), component=df["component"].str.strip())
    total = df.groupby("entity_id")["weight"].transform("sum")
    if (total == 0).any():
        raise ValueError(f"zero total weight in sensors: {path}")
    df = df.assign(weight=df["weight"] / total)
    groups = df.groupby("entity_id", sort=False)
    sensors = {str(e): dict(zip(g["component"], g["weight"], strict=True)) for e, g in groups}
    try:
        for entity in sensors:
            expand(entity, sensors)
    except ValueError as err:
        raise ValueError(f"{err} in {path}") from err
    return sensors


def read_offsets(path: Path | None) -> dict[str, float]:
    """Read current offsets (position -> offset); empty if no path."""
    if path is None:
        return {}
    df = _csv(_lines(path), dtype={"position": str})
    return dict(zip(df["position"].str.strip(), df["offset"].astype(float), strict=True))


# --- model ---
def _combine(terms: Iterable[tuple[float, dict[str, float]]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for w, parts in terms:
        for q, wq in parts.items():
            out[q] = out.get(q, 0.0) + w * wq
    return out


def _expand(entity: str, sensors: dict, stack: tuple[str, ...]) -> dict[str, float]:
    if entity in stack:
        raise ValueError(f"cycle in sensors: {' -> '.join([*stack, entity])}")
    return _combine(
        (w, _expand(c, sensors, (*stack, entity)) if c in sensors else {c: 1.0}) for c, w in sensors[entity].items()
    )


def expand(entity: str, sensors: dict) -> dict[str, float]:
    """Fully expand an entity into {position: weight}."""
    return _expand(entity, sensors, ())


def _trimmed_mean(values: np.ndarray, trim: float) -> float:
    k = int(len(values) * trim)
    return float(np.sort(values)[k : len(values) - k].mean())


def build_equations(
    ref: pd.Series,
    ha: dict[str, pd.Series],
    segments: pd.DataFrame,
    sensors: dict[str, dict[str, float]],
    settle: str = "5min",
    trim_end: str = "5min",
    trim: float = 0.1,
    min_points: int = 30,
) -> list[Equation]:
    """Build one offset equation per (segment, usable entity); segments are numbered from 1."""
    missing = sorted(set(sensors) - set(ha))
    if missing:
        warnings.warn(f"sensors entities without HA data (ignored): {', '.join(missing)}", stacklevel=2)
    full = {e: expand(e, sensors) for e in sensors}
    proxies = {next(iter(c)): e for e, c in sensors.items() if len(c) == 1 and e in ha and next(iter(c)) not in sensors}
    readings = {**{q: ha[e] for q, e in proxies.items()}, **{e: ha[e] for e in sensors if e in ha}}

    def terms(c: str) -> dict[str, float]:
        return full.get(c, {c: 1.0})

    def asof(s: pd.Series, grid: pd.DatetimeIndex) -> pd.Series:
        # step function: last state at or before t (NaN states propagate like values)
        return s.reindex(grid, method="ffill")

    equations = []
    rows = zip(segments["position"], segments["start"], segments["end"], strict=True)
    for seg_id, (p, seg_start, seg_end) in enumerate(rows, start=1):
        start, end = seg_start + pd.Timedelta(settle), seg_end - pd.Timedelta(trim_end)
        grid = pd.DatetimeIndex(ref.index[(ref.index >= start) & (ref.index < end)])
        candidates = [e for e in sensors if p in full[e]]
        if not candidates:
            warnings.warn(f"segment {seg_id}: position {p!r} not found in sensors", stacklevel=2)
        for e in (e for e in candidates if e in ha):
            comps = sensors[e]
            # a tighter equation exists: a component with its own reading contains p, or p has another proxy
            tighter_child = any(c != p and c in readings and p in terms(c) for c in comps)
            own_proxy = p in comps and proxies.get(p, e) != e
            if tighter_child or own_proxy:
                continue
            known = {c: w for c, w in comps.items() if c != p and c in readings and p not in terms(c)}
            unknown = _combine((w, terms(c)) for c, w in comps.items() if c not in known)
            # y(t) = h_e - sum_known w_c*h_c - sum_unknown w_q*T_ref  ==  sum_unknown w_q*err_q
            y = (
                asof(ha[e], grid)
                - sum(unknown.values()) * ref.reindex(grid)
                - sum((w * asof(readings[c], grid) for c, w in known.items()), pd.Series(0.0, index=grid))
            ).dropna()
            if len(y) < min_points:
                warnings.warn(f"segment {seg_id} ({p}), entity {e}: only {len(y)} points, dropped", stacklevel=2)
                continue
            value = _trimmed_mean(y.to_numpy(), trim)
            equations.append(Equation(seg_id, p, e, start, end, y.rename(e), unknown, set(unknown) != {p}, value))
    return equations


def _round_step(x: np.ndarray, step: float) -> np.ndarray:
    return np.round(np.round(x / step) * step, 6)


def solve(
    equations: list[Equation], current: dict[str, float] | None = None, shift: float = 0.0, step: float = 0.1
) -> pd.DataFrame:
    """Solve all equations jointly (least squares) and return the offsets table."""
    if not equations:
        raise ValueError("no equations to solve")
    current = current or {}
    measured = sorted({q for eq in equations for q in eq.weights})
    A = np.array([[eq.weights.get(p, 0.0) for p in measured] for eq in equations])
    b = np.array([eq.value for eq in equations])
    err = np.linalg.lstsq(A, b, rcond=None)[0]
    # e_p lies in the row space of A iff the projector pinv(A) @ A maps e_p onto itself
    identifiable = np.abs(np.linalg.pinv(A) @ A - np.eye(len(measured))).max(axis=0) < IDENT_TOL
    df = pd.DataFrame(
        {"position": measured, "delta": -err + shift, "identifiable": identifiable, "n_equations": (A != 0).sum(0)}
    )
    # positions only in current offsets keep their offset so a re-fed offsets.csv stays complete
    rest = pd.DataFrame({"position": sorted(set(current) - set(measured))})
    df = pd.concat([df, rest.assign(delta=0.0, identifiable=False, n_equations=0)], ignore_index=True)
    cur = df["position"].map(current).fillna(0.0).to_numpy(float)
    new = cur + df["delta"].to_numpy(float)
    return (
        df.assign(
            offset=_round_step(new, step),
            delta_rounded=_round_step(df["delta"].to_numpy(float), step),
            current_offset=cur,
            new_offset=new,
        )
        .round({"delta": 3, "current_offset": 3, "new_offset": 3})
        .sort_values("position", ignore_index=True)[OFFSET_COLS]
    )


# --- outputs ---
def _deltas(result: pd.DataFrame) -> dict[str, float]:
    return dict(zip(result["position"], result["delta"], strict=True))


def segments_table(equations: list[Equation], result: pd.DataFrame, tz: str, shift: float = 0.0) -> pd.DataFrame:
    """Per-equation statistics and residuals (segments.csv content)."""
    delta = _deltas(result)
    # residual b - A @ err with err_q = shift - delta_q
    rows = [
        (eq.segment, eq.position, eq.entity, eq.start, eq.end, eq.n, eq.mean, eq.median, eq.value, eq.sd)
        + (eq.homogeneity, eq.value - sum(w * (shift - delta[q]) for q, w in eq.weights.items()))
        for eq in equations
    ]
    df = pd.DataFrame(rows, columns=SEGMENT_COLS)
    local = {c: df[c].dt.tz_convert(tz).dt.strftime("%Y-%m-%d %H:%M") for c in ("start", "end")}
    return df.assign(**local).round(3)


def plot(
    ref: pd.Series,
    ha: dict[str, pd.Series],
    segments: pd.DataFrame,
    equations: list[Equation],
    result: pd.DataFrame,
    path: Path,
    tz: str = "Europe/Berlin",
    px_per_hour: float = 28,
    dpi: float = 110,
    show: bool = False,
) -> None:
    """Plot temperatures, per-equation differences and deltas; save to path (width scales with the time span)."""
    import matplotlib  # optional dependency, only needed for plotting

    if not show:
        matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    lo, hi = segments["start"].min() - pd.Timedelta("2h"), segments["end"].max() + pd.Timedelta("2h")
    width = max(BASE_SIZE[0], (hi - lo) / pd.Timedelta("1h") * px_per_hour / dpi + LEGEND_IN)
    if width * dpi > MAX_PX:
        warnings.warn(f"plot width {width * dpi:.0f} px capped at {MAX_PX} px; lower --px-per-hour", stacklevel=2)
        width = MAX_PX / dpi
    # legends of panels 1/2 hold one entry per equation plus two fixed ones; grow height so they are not clipped
    height = BASE_SIZE[1] + 0.5 * max(0, len(equations) + 2 - 12)
    fig = plt.figure(figsize=(width, height), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 2, 1.4])
    ax_t = fig.add_subplot(gs[0])
    ax_d = fig.add_subplot(gs[1], sharex=ax_t)
    ax_b = fig.add_subplot(gs[2], sharex=ax_t)

    label = "HA entities (all)"
    for s in ha.values():
        s = s[(s.index >= lo - pd.Timedelta("1D")) & (s.index <= hi)]
        if s.notna().any():
            ax_t.step(s.index, s, where="post", color=HA_COLOR, lw=0.7, label=label)
            label = None
    r = ref[(ref.index >= lo) & (ref.index <= hi)]
    ax_t.plot(r.index, r, color=REF_COLOR, lw=1.4, label="TempPro", zorder=5)
    delta = _deltas(result)
    identifiable = dict(zip(result["position"], result["identifiable"], strict=True))
    rows = zip(segments["position"], segments["start"], segments["end"], strict=True)
    for seg_id, (position, start, end) in enumerate(rows, start=1):
        color = SEG_COLORS[(seg_id - 1) % len(SEG_COLORS)]
        for ax in (ax_t, ax_d, ax_b):
            ax.axvspan(start, end, color=color, alpha=0.1)
        mid, trans = start + (end - start) / 2, ax_t.get_xaxis_transform()
        ax_t.text(mid, 0.98, position, transform=trans, color=color, **SEG_LABEL)
        entities = "\n".join(eq.entity.removeprefix("sensor.") for eq in equations if eq.segment == seg_id)
        ax_t.text(mid, 0.93, entities or "(no equation)", transform=trans, color=color, **ENTITY_LABEL)
        if position in delta:  # bar spans the segment so it lines up with the panels above
            hatch = "" if identifiable[position] else "//"
            bar = ax_b.bar(start, delta[position], end - start, align="edge", color=color, hatch=hatch, edgecolor="0.2")
            ax_b.bar_label(bar, labels=[f"{position}\n{delta[position]:+.2f} K"], padding=2, fontsize=9)

    for eq in equations:
        color = SEG_COLORS[(eq.segment - 1) % len(SEG_COLORS)]
        name = f"{eq.entity.removeprefix('sensor.')} [{eq.position}]"
        ax_t.plot(eq.y.index, ha[eq.entity].reindex(eq.y.index, method="ffill"), color=color, lw=1.2, label=name)
        ax_d.plot(eq.y.index, eq.y, color=color, lw=0.8, label=f"y: {name}")
        ax_d.hlines(eq.value, eq.y.index[0], eq.y.index[-1], color=color, lw=2)
        corrected = eq.y + sum(w * delta[q] for q, w in eq.weights.items())
        ax_d.plot(eq.y.index, corrected, color=color, lw=0.8, ls=":")
    ax_d.axhline(0, color="0.4", lw=0.8)
    ax_d.plot([], [], color="0.3", ls=":", label="corrected (y + Σ w·delta)")
    ax_d.plot([], [], color="0.3", lw=2, label="trimmed mean")

    ax_t.set(ylabel="Temperature [°C]", title="HA entities vs. TempPro reference", xlim=(lo, hi))
    ax_d.set(ylabel="Difference HA − ref [K]", title="Per-equation difference y(t)")
    locator = mdates.AutoDateLocator(tz=tz)
    ax_b.xaxis.set_major_locator(locator)
    ax_b.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=tz))
    for ax in (ax_t, ax_d):
        ax.tick_params(labelbottom=False)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    for ax in (ax_t, ax_d, ax_b):
        ax.grid(alpha=0.3)

    ax_b.axhline(0, color="0.4", lw=0.8)
    ax_b.margins(y=0.45)
    ax_b.set(ylabel="delta [K]", title="Offset change per position (hatched = not identifiable)")
    fig.savefig(path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    ap.add_argument("--temppro", type=Path, nargs="+", required=True, help="TempPro CSV export(s)")
    ap.add_argument("--ha", type=Path, nargs="+", required=True, help="HA history CSV(s)")
    ap.add_argument("--assignment", type=Path, required=True, help="timeline: date,time,label (segment end)")
    ap.add_argument("--sensors", type=Path, required=True, help="entity_id,component,weight mapping")
    ap.add_argument("--offsets", type=Path, help="current offsets (position,offset); missing -> 0")
    ap.add_argument("--out", type=Path, default=Path("out"), help="output directory (default: out)")
    ap.add_argument("--tz", default="Europe/Berlin", help="local time zone of TempPro/assignment")
    ap.add_argument("--settle", default="5min", help="skip at segment start (default: 5min)")
    ap.add_argument("--trim-end", default="5min", help="skip at segment end (default: 5min)")
    ap.add_argument("--trim", type=float, default=0.1, help="trimmed-mean fraction per side (default: 0.1)")
    ap.add_argument("--min-points", type=int, default=30, help="minimum points per equation (default: 30)")
    ap.add_argument("--shift", type=float, default=0.0, help="shift all positions by K (default: 0)")
    ap.add_argument("--step", type=float, default=0.1, help="offset rounding step (default: 0.1)")
    ap.add_argument("--px-per-hour", type=float, default=28, help="plot width per hour of timeline (default: 28)")
    ap.add_argument("--dpi", type=float, default=110, help="plot resolution (default: 110)")
    ap.add_argument("--show", action="store_true", help="open an interactive plot window")
    ap.add_argument("--no-plot", action="store_true", help="skip plot.png (matplotlib not needed)")
    args = ap.parse_args(argv)

    ref = read_temppro(args.temppro, args.tz)
    ha = read_ha(args.ha)
    segments = read_assignment(args.assignment, args.tz)
    sensors = read_sensors(args.sensors)
    equations = build_equations(ref, ha, segments, sensors, args.settle, args.trim_end, args.trim, args.min_points)
    if not equations:
        print("no usable equations - check assignment labels and sensors mapping")
        return 1
    result = solve(equations, read_offsets(args.offsets), args.shift, args.step)

    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "offsets.csv", index=False, encoding=CSV_ENCODING)
    table = segments_table(equations, result, args.tz, args.shift)
    table.to_csv(args.out / "segments.csv", index=False, encoding=CSV_ENCODING)
    print(result.to_string(index=False))
    print(f"written to {args.out.resolve()}")
    if args.no_plot:
        return 0
    if importlib.util.find_spec("matplotlib") is None:
        warnings.warn("matplotlib not installed - plot skipped (use --no-plot to silence)", stacklevel=2)
        return 0
    plot(ref, ha, segments, equations, result, args.out / "plot.png", args.tz, args.px_per_hour, args.dpi, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
