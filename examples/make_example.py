"""Generate synthetic example data in the real file formats, with known sensor errors.

Usage:
    python examples/make_example.py [out_dir]        (default: examples/data)

Scenario (2 days, crosses the DST switch on 29.03.2026): a TempPro logger visits six sensor positions.
- Room A: single sensor
- Room B north / south: room_b is the mean of both, only the north sensor has its own entity
- Zone C1..C3: nested chain (C1 -> zone_c1; zone_c1 & C2 -> zone_c12; zone_c12 & C3 -> zone_c)
Expected tool result: delta = -ERRORS[position].
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
BOM = "\ufeff"
ERRORS = {"Room A": 0.4, "Room B north": 0.2, "Room B south": -0.3, "Zone C1": 0.15, "Zone C2": -0.25}
ERRORS |= {"Zone C3": 0.35}
# true temperature of each spot relative to a common base temperature (positions really differ)
SPOT = {"Room A": 1.0, "Room B north": 0.3, "Room B south": -0.2, "Zone C1": -1.0, "Zone C2": -1.3}
SPOT |= {"Zone C3": -0.7, "Elsewhere": 0.5}
TIMELINE = [
    ("28.03.2026", "8:00", "START"),
    ("28.03.2026", "16:00", "Room A"),
    ("29.03.2026", "0:00", "Room B north"),
    ("29.03.2026", "8:00", "Room B south"),  # 7 h only: DST switch at 2:00
    ("29.03.2026", "10:00", "-"),  # pause: logger carried around
    ("29.03.2026", "18:00", "Zone C1"),
    ("30.03.2026", "2:00", "Zone C2"),
    ("30.03.2026", "10:00", "Zone C3"),
]
SENSORS = """\
# entity_id,component,weight - one line per component; component = position (as in Assignment.csv) or entity_id
# weights are relative (normalized per entity). Entities not listed here are only plotted.
entity_id,component,weight
sensor.room_a,Room A,1
sensor.room_b_north,Room B north,1
# room_b = mean of both room B sensors (flat notation; writing sensor.room_b_north instead of Room B north is equal)
sensor.room_b,Room B north,1
sensor.room_b,Room B south,1
# zone C: nested chain C1 -> zone_c1; zone_c1 & C2 -> zone_c12; zone_c12 & C3 -> zone_c
sensor.zone_c1,Zone C1,1
sensor.zone_c12,sensor.zone_c1,1
sensor.zone_c12,Zone C2,1
sensor.zone_c,sensor.zone_c12,1
sensor.zone_c,Zone C3,1
"""


def simulate(seed: int = 1) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Return the TempPro reading and HA entity values on a 1-min UTC grid."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(pd.Timestamp("2026-03-28 06:00", tz=TZ), pd.Timestamp("2026-03-30 12:00", tz=TZ), freq="1min")
    hours = ((t - t[0]) / pd.Timedelta("1h")).to_numpy()
    base = 20.5 + 0.6 * np.sin(2 * np.pi * (hours - 10) / 24)
    true = {p: base + off + np.cumsum(rng.normal(0, 0.004, len(t))) for p, off in SPOT.items()}
    raw = {p: np.round(true[p] + ERRORS.get(p, 0.0), 1) for p in SPOT}

    c12 = np.round((raw["Zone C1"] + raw["Zone C2"]) / 2, 2)
    entities = {
        "sensor.room_a": raw["Room A"],
        "sensor.room_b_north": raw["Room B north"],
        "sensor.room_b": np.round((raw["Room B north"] + raw["Room B south"]) / 2, 2),
        "sensor.zone_c1": raw["Zone C1"],
        "sensor.zone_c12": c12,
        "sensor.zone_c": np.round((c12 + raw["Zone C3"]) / 2, 2),
        "sensor.elsewhere": raw["Elsewhere"],
        "sensor.average": np.round(np.mean(list(raw.values()), axis=0), 2),
    }

    # where the logger is: assigned position during a segment, elsewhere otherwise
    times = [pd.Timestamp(pd.to_datetime(f"{d} {h}", format="%d.%m.%Y %H:%M"), tz=TZ) for d, h, _ in TIMELINE]
    where = np.full(len(t), list(SPOT).index("Elsewhere"))
    for start, end, (_, _, label) in zip(times, times[1:], TIMELINE[1:], strict=False):
        if label in SPOT:
            where[(t >= start) & (t < end)] = list(SPOT).index(label)
    at_logger = np.choose(where, list(true.values()))
    lagged = pd.Series(at_logger).ewm(alpha=1 - np.exp(-1 / 3), adjust=False).mean()  # 3-min sensor time constant
    utc = t.tz_convert("UTC")
    ref = pd.Series(np.round(lagged.to_numpy() + rng.normal(0, 0.02, len(t)), 1), index=utc)
    return ref, {e: pd.Series(v, index=utc) for e, v in entities.items()}


def _write(path: Path, lines: list[str], bom_per_line: bool = False) -> None:
    prefix = BOM if bom_per_line else ""
    path.write_text("".join(f"{prefix}{line}\n" for line in lines), encoding="utf-8", newline="\n")


def write(out: Path, seed: int = 1) -> None:
    """Write TempPro.csv, history.csv, Assignment.csv and sensors.csv to out."""
    rng = np.random.default_rng(seed + 1)
    ref, ha = simulate(seed)
    out.mkdir(parents=True, exist_ok=True)

    local = pd.DatetimeIndex(ref.index).tz_convert(TZ)
    values = [f"{v:.1f},45" for v in ref]
    values[:30] = ["-,-"] * 30  # logger running before the first measurement
    rows = [f"{t:%d.%m.%Y},{t.hour}:{t.minute:02d},{v}" for t, v in zip(local, values, strict=True)]
    head = [
        "Zeitstempel für Abtastfrequenz alle 1 Min.",
        "Datum,Uhrzeit,Temperatur_Celsius,Relative_Luftfeuchtigkeit(%)",
    ]
    _write(out / "TempPro.csv", head + rows, bom_per_line=True)

    gap = pd.Timestamp("2026-03-28 12:00", tz=TZ).tz_convert("UTC")  # 20 min outage of room A
    frames = []
    for entity, s in ha.items():
        s = s[s.ne(s.shift())].astype(str)  # HA stores state changes only
        if entity == "sensor.room_a":
            s = s[(s.index < gap) | (s.index >= gap + pd.Timedelta("20min"))]
            s = pd.concat([s, pd.Series("unavailable", index=[gap])]).sort_index()
        frames.append(pd.DataFrame({"entity_id": entity, "state": s.to_numpy(), "t": s.index}))
    df = pd.concat(frames, ignore_index=True)
    df["t"] += pd.to_timedelta(rng.integers(0, 59_000, len(df)), unit="ms")  # HA updates are not minute-aligned
    with_ms = df["t"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z"
    df["last_changed"] = with_ms.where(rng.random(len(df)) > 0.1, df["t"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    df = pd.concat([df, df.sample(5, random_state=seed)]).sort_values(["entity_id", "t"])  # exports contain duplicates
    df[["entity_id", "state", "last_changed"]].to_csv(out / "history.csv", index=False, lineterminator="\n")

    _write(out / "Assignment.csv", [",".join(row) for row in TIMELINE], bom_per_line=True)
    (out / "sensors.csv").write_text(SENSORS, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
    write(target)
    print(f"example data written to {target.resolve()}")
