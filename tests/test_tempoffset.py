import importlib
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import tempoffset as to

BOM = "\ufeff"
T0 = pd.Timestamp("2026-12-10 06:00", tz="UTC")  # = 07:00 Europe/Berlin
ERR = {"A": 0.37, "B": -0.52, "C": 0.11, "S1": 0.3, "S2": -0.2, "S3": 0.45, "S4": -0.15}
BED = {  # nested bedroom as returned by read_sensors (normalized weights)
    "L": {"S1": 1.0},
    "BB": {"L": 0.5, "S2": 0.5},
    "TB": {"BB": 0.5, "S3": 0.5},
    "R": {"TB": 0.5, "S4": 0.5},
}
BED_EXP = {
    "L": {"S1": 1.0},
    "BB": {"S1": 0.5, "S2": 0.5},
    "TB": {"S1": 0.25, "S2": 0.25, "S3": 0.5},
    "R": {"S1": 0.125, "S2": 0.125, "S3": 0.25, "S4": 0.5},
}
OFFSET_COLS = "position offset delta delta_rounded current_offset new_offset identifiable n_equations".split()
SEGMENT_COLS = "segment position entity start end n mean median trimmed_mean sd homogeneity residual".split()
TEMPPRO_HEAD = [
    "Zeitstempel für Abtastfrequenz alle 1 Min.",
    "Datum,Uhrzeit,Temperatur_Celsius,Relative_Luftfeuchtigkeit(%)",
]


def _write(path, lines, bom=True):
    path.write_text("".join(f"{BOM if bom else ''}{line}\n" for line in lines), encoding="utf-8")
    return path


def _temppro_file(path, start_minute, values):
    rows = [f"10.12.2026,8:{start_minute + i:02d},{v},45" for i, v in enumerate(values)]
    return _write(path, TEMPPRO_HEAD + rows)


def _ts(minutes):
    return T0 + pd.Timedelta(minutes=minutes)


def _ref(minutes=360):
    idx = pd.date_range(T0, periods=minutes, freq="min")
    return pd.Series(20 + np.round(np.sin(np.arange(minutes) / 30), 1), index=idx, name="temppro")


def _ha(ref, expansions, errors=ERR, bias=None):
    """HA readings in a homogeneous room: true temp = ref, entity = weighted sensor errors; reported 20 s early."""
    out = {}
    for entity, weights in expansions.items():
        values = ref + sum(w * errors[q] for q, w in weights.items())
        if bias is not None:
            values = values + bias
        out[entity] = pd.Series(values.to_numpy(), index=ref.index - pd.Timedelta(seconds=20))
    return out


def _segments(*rows):
    return pd.DataFrame([(p, _ts(a), _ts(b)) for p, a, b in rows], columns=["position", "start", "end"])


def _by_key(equations):
    return {(e.position, e.entity): e for e in equations}


# --- readers ---


def test_read_temppro_strips_bom_skips_preamble_and_missing(tmp_path):
    f = _write(
        tmp_path / "t.csv", TEMPPRO_HEAD + ["10.12.2026,0:00,-,-", "10.12.2026,8:00,20.2,45", "10.12.2026,8:01,20.3,45"]
    )
    ref = to.read_temppro([f])
    assert ref.name == "temppro"
    assert list(ref.index) == [pd.Timestamp("2026-12-10 07:00", tz="UTC"), pd.Timestamp("2026-12-10 07:01", tz="UTC")]
    assert ref.to_list() == pytest.approx([20.2, 20.3])


def test_read_temppro_converts_dst_and_drops_ambiguous_nonexistent(tmp_path):
    rows = ["29.03.2026,2:30,19.0,40", "01.07.2026,12:00,25.0,50", "25.10.2026,2:30,19.5,40", "10.12.2026,8:00,20.2,45"]
    ref = to.read_temppro([_write(tmp_path / "t.csv", TEMPPRO_HEAD + rows)])
    assert list(ref.index) == [pd.Timestamp("2026-07-01 10:00", tz="UTC"), pd.Timestamp("2026-12-10 07:00", tz="UTC")]
    assert ref.to_list() == pytest.approx([25.0, 20.2])


def test_read_temppro_rejects_file_without_header(tmp_path):
    with pytest.raises(ValueError):
        to.read_temppro([_write(tmp_path / "t.csv", ["Zeitstempel", "10.12.2026,8:00,20.2,45"])])


def test_read_temppro_merges_overlapping_files(tmp_path):
    f1 = _temppro_file(tmp_path / "a.csv", 0, [20.0, 20.1, 20.2, 20.3])
    f2 = _temppro_file(tmp_path / "b.csv", 2, [20.2, 20.3, 20.4, 20.5])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = to.read_temppro([f2, f1])
    assert ref.index.is_monotonic_increasing and ref.index.is_unique
    assert ref.to_list() == pytest.approx([20.0, 20.1, 20.2, 20.3, 20.4, 20.5])


@pytest.mark.parametrize(("order", "expected"), [((0, 1), 20.2), ((1, 0), 20.5)])
def test_read_temppro_conflicting_duplicates_warn_and_first_file_wins(tmp_path, order, expected):
    files = [
        _temppro_file(tmp_path / "a.csv", 0, [20.0, 20.1, 20.2]),
        _temppro_file(tmp_path / "b.csv", 2, [20.5, 20.6]),
    ]
    with pytest.warns(UserWarning):
        ref = to.read_temppro([files[i] for i in order])
    assert len(ref) == 4 and ref.index.is_unique
    assert ref[pd.Timestamp("2026-12-10 07:02", tz="UTC")] == pytest.approx(expected)


def test_read_ha_parses_mixed_timestamps_and_non_numeric(tmp_path):
    f = _write(
        tmp_path / "h.csv",
        [
            "entity_id,state,last_changed",
            "sensor.x,21.5,2026-12-10T08:00:00.123Z",
            "sensor.x,unknown,2026-12-10T08:05:00Z",
            "sensor.x,21.7,2026-12-10T07:00:00Z",
            "sensor.y,unavailable,2026-12-10T08:00:00.000Z",
        ],
    )
    ha = to.read_ha([f])
    x = ha["sensor.x"]
    assert list(x.index) == list(
        pd.to_datetime(["2026-12-10T07:00:00Z", "2026-12-10T08:00:00.123Z", "2026-12-10T08:05Z"], format="ISO8601")
    )
    assert x.iloc[:2].to_list() == pytest.approx([21.7, 21.5])
    assert np.isnan(x.iloc[2]) and ha["sensor.y"].isna().all()


def test_read_ha_keeps_last_duplicate(tmp_path):
    f1 = _write(tmp_path / "h1.csv", ["entity_id,state,last_changed", "sensor.x,22.0,2026-12-10T08:10:00.000Z"])
    f2 = _write(
        tmp_path / "h2.csv",
        [
            "entity_id,state,last_changed",
            "sensor.x,22.1,2026-12-10T08:10:00.000Z",
            "sensor.x,22.3,2026-12-10T08:10:00Z",
        ],
    )
    x = to.read_ha([f1, f2])["sensor.x"]
    assert len(x) == 1 and x.iloc[0] == pytest.approx(22.3)


def test_read_assignment_builds_segments_with_pauses_and_comments(tmp_path):
    lines = ["# setup", "10.12.2026,8:00,Start", "10.12.2026,9:00,Raum Ä", "", "10.12.2026,9:30,-"]
    lines += ["10.12.2026,10:00,Pos B", "10.12.2026,11:00,Raum Ä"]
    seg = to.read_assignment(_write(tmp_path / "a.csv", lines))
    utc = [pd.Timestamp(f"2026-12-10 {h}", tz="UTC") for h in ["07:00", "08:00", "08:30", "09:00", "10:00"]]
    assert seg["position"].to_list() == ["Raum Ä", "Pos B", "Raum Ä"]
    assert seg["start"].to_list() == [utc[0], utc[2], utc[3]]
    assert seg["end"].to_list() == [utc[1], utc[3], utc[4]]


@pytest.mark.parametrize("last", ["8:30", "9:00"])
def test_read_assignment_rejects_non_ascending(tmp_path, last):
    lines = ["10.12.2026,8:00,START", "10.12.2026,9:00,A", f"10.12.2026,{last},B"]
    with pytest.raises(ValueError):
        to.read_assignment(_write(tmp_path / "a.csv", lines))


def test_read_sensors_normalizes_weights_and_skips_comments(tmp_path):
    lines = ["# mapping", "entity_id,component,weight", "sensor.ab,Pos A,1", "sensor.ab,Pos B,3", "# nested"]
    lines += ["sensor.r,sensor.ab,1", "sensor.r,Raum Ä,1"]
    sensors = to.read_sensors(_write(tmp_path / "s.csv", lines))
    assert sensors == {
        "sensor.ab": pytest.approx({"Pos A": 0.25, "Pos B": 0.75}),
        "sensor.r": pytest.approx({"sensor.ab": 0.5, "Raum Ä": 0.5}),
    }


def test_expand_nested_chain(tmp_path):
    lines = ["entity_id,component,weight", "L,S1,1", "BB,L,1", "BB,S2,1", "TB,BB,1", "TB,S3,1", "R,TB,1", "R,S4,1"]
    sensors = to.read_sensors(_write(tmp_path / "s.csv", lines))
    assert to.expand("R", sensors) == pytest.approx(BED_EXP["R"])
    assert to.expand("TB", sensors) == pytest.approx(BED_EXP["TB"])


@pytest.mark.parametrize(
    "rows",
    [["sensor.a,sensor.b,1", "sensor.a,P,1", "sensor.b,sensor.a,1"], ["sensor.a,P,1", "sensor.z,Q,0", "sensor.z,R,0"]],
    ids=["cycle", "zero_weight"],
)
def test_read_sensors_rejects_invalid_mapping(tmp_path, rows):
    with pytest.raises(ValueError):
        to.read_sensors(_write(tmp_path / "s.csv", ["entity_id,component,weight"] + rows))


def test_read_offsets_ignores_extra_columns(tmp_path):
    lines = [",".join(OFFSET_COLS), "Pos A,0.3,0.1,0.1,0.2,0.3,True,1", "Raum Ä,-0.2,0,0,-0.2,-0.2,False,2"]
    assert to.read_offsets(_write(tmp_path / "o.csv", lines)) == pytest.approx({"Pos A": 0.3, "Raum Ä": -0.2})
    assert to.read_offsets(None) == {}


# --- equations ---


def test_forward_fill_holds_last_state_and_nan_interrupts():
    ref = pd.Series(20.0, index=pd.date_range(T0, periods=360, freq="min"))
    times = [_ts(0), _ts(140.5), _ts(160.5), _ts(180)]  # 06:00, 08:20:30, 08:40:30, 09:00 (exactly on grid)
    ha = {"e_a": pd.Series([20.5, np.nan, 21.0, 22.0], index=times)}
    (eq,) = to.build_equations(ref, ha, _segments(("A", 120, 190)), {"e_a": {"A": 1.0}}, min_points=10)
    assert eq.n == len(eq.y) == 16 + 19 + 5
    assert eq.y[_ts(140)] == pytest.approx(0.5)
    assert not ((eq.y.index > _ts(140)) & (eq.y.index <= _ts(160))).any()
    assert eq.y[_ts(161)] == pytest.approx(1.0) and eq.y[_ts(179)] == pytest.approx(1.0)
    assert eq.y[_ts(180)] == pytest.approx(2.0)


def test_settle_and_trim_end_exclude_segment_edges():
    ref = _ref()
    minute = np.arange(len(ref))
    garbage = pd.Series(np.where((minute < 5) | ((minute >= 65) & (minute < 70)), 10.0, 0.0), index=ref.index)
    ha = _ha(ref, {"e_a": {"A": 1.0}}, bias=garbage)
    (eq,) = to.build_equations(ref, ha, _segments(("A", 0, 70)), {"e_a": {"A": 1.0}})
    assert eq.n == 60 and eq.y.index.min() == _ts(5) and eq.y.index.max() == _ts(64)
    assert eq.value == pytest.approx(ERR["A"]) and eq.mean == pytest.approx(ERR["A"])


def test_too_few_points_drops_equation_with_warning():
    ref = _ref()
    with pytest.warns(UserWarning):
        eqs = to.build_equations(ref, _ha(ref, {"e_a": {"A": 1.0}}), _segments(("A", 0, 20)), {"e_a": {"A": 1.0}})
    assert eqs == []


def test_single_position_entity_used_and_unrelated_entity_ignored():
    ref = _ref()
    sensors = {"e_a": {"A": 1.0}, "e_b": {"B": 1.0}}
    eqs = to.build_equations(ref, _ha(ref, sensors), _segments(("A", 0, 70)), sensors)
    (eq,) = eqs
    assert (eq.position, eq.entity, eq.homogeneity) == ("A", "e_a", False)
    assert eq.weights == pytest.approx({"A": 1.0}) and eq.value == pytest.approx(ERR["A"])


def test_combo_with_proxy_substitutes_reading():
    ref = _ref()
    sensors = {"e_ab": {"A": 0.5, "B": 0.5}, "e_b": {"B": 1.0}}
    ha = _ha(ref, {"e_ab": {"A": 0.5, "B": 0.5}, "e_b": {"B": 1.0}})
    (eq,) = to.build_equations(ref, ha, _segments(("A", 0, 70)), sensors)
    assert (eq.entity, eq.homogeneity) == ("e_ab", False)
    assert eq.weights == pytest.approx({"A": 0.5}) and eq.value == pytest.approx(0.5 * ERR["A"])


def test_combo_without_proxy_assumes_homogeneity():
    ref = _ref()
    sensors = {"e_ab": {"A": 0.5, "B": 0.5}}
    (eq,) = to.build_equations(ref, _ha(ref, sensors), _segments(("A", 0, 70)), sensors)
    assert (eq.entity, eq.homogeneity) == ("e_ab", True)
    assert eq.weights == pytest.approx({"A": 0.5, "B": 0.5})
    assert eq.value == pytest.approx(0.5 * (ERR["A"] + ERR["B"]))


def test_nested_chain_uses_tightest_equation_per_segment():
    ref = _ref()
    segs = _segments(("S1", 0, 70), ("S2", 70, 140), ("S3", 140, 210), ("S4", 210, 280))
    eqs = _by_key(to.build_equations(ref, _ha(ref, BED_EXP), segs, BED))
    assert set(eqs) == {("S1", "L"), ("S2", "BB"), ("S3", "TB"), ("S4", "R")}
    for (p, _), eq in eqs.items():
        w = 1.0 if p == "S1" else 0.5
        assert not eq.homogeneity and eq.weights == pytest.approx({p: w})
        assert eq.value == pytest.approx(w * ERR[p])


@pytest.mark.parametrize("raum", [{"T": 0.5, "U": 0.5}, {"ii": 0.5, "U": 0.5}], ids=["flat", "nested"])
def test_combo_skipped_where_position_has_own_proxy(raum):
    ref = _ref()
    sensors = {"ii": {"T": 1.0}, "raum": raum}
    errors = {"T": 0.25, "U": -0.4}
    ha = _ha(ref, {"ii": {"T": 1.0}, "raum": {"T": 0.5, "U": 0.5}}, errors)
    eqs = _by_key(to.build_equations(ref, ha, _segments(("T", 0, 70), ("U", 70, 140)), sensors))
    assert set(eqs) == {("T", "ii"), ("U", "raum")}
    u = eqs["U", "raum"]
    assert not u.homogeneity and u.weights == pytest.approx({"U": 0.5})
    assert u.value == pytest.approx(0.5 * errors["U"]) and u.n == 60
    assert eqs["T", "ii"].value == pytest.approx(errors["T"])


def test_trimmed_mean_ignores_short_spike():
    ref = _ref()
    spike = pd.Series(0.0, index=ref.index)
    spike.iloc[30:33] = 5.0
    ha = _ha(ref, {"e_a": {"A": 1.0}}, bias=spike)
    (eq,) = to.build_equations(ref, ha, _segments(("A", 0, 70)), {"e_a": {"A": 1.0}})
    assert eq.value == pytest.approx(ERR["A"])
    assert eq.mean == pytest.approx(ERR["A"] + 3 * 5.0 / 60)


def test_trimmed_mean_cuts_floor_of_trim_times_n():
    ref = _ref()
    spike = pd.Series(0.0, index=ref.index)
    spike.iloc[30:37] = 5.0  # 7 of 60 points; trim 0.11 -> cut floor(6.6) = 6 each side, one spike survives
    ha = _ha(ref, {"e_a": {"A": 1.0}}, bias=spike)
    (eq,) = to.build_equations(ref, ha, _segments(("A", 0, 70)), {"e_a": {"A": 1.0}}, trim=0.11)
    assert eq.value == pytest.approx(ERR["A"] + 5.0 / 48)


def test_segments_numbered_from_one_in_row_order():
    ref = _ref()
    sensors = {"e_a": {"A": 1.0}, "e_c": {"C": 1.0}}
    eqs = to.build_equations(ref, _ha(ref, sensors), _segments(("A", 0, 70), ("C", 140, 210)), sensors)
    assert {e.position: e.segment for e in eqs} == {"A": 1, "C": 2}


# --- solve ---


def _solve_setup(sensors, *rows, **kw):
    ref = _ref()
    expansions = {e: to.expand(e, sensors) for e in sensors}
    eqs = to.build_equations(ref, _ha(ref, expansions), _segments(*rows), sensors)
    return to.solve(eqs, **kw).set_index("position")


def test_solve_recovers_injected_errors():
    sensors = {"e_a": {"A": 1.0}, "e_ab": {"A": 0.5, "B": 0.5}, "e_c": {"C": 1.0}}
    res = _solve_setup(sensors, ("A", 0, 70), ("B", 70, 140), ("C", 140, 210))
    assert ["position"] + list(res.columns) == OFFSET_COLS
    assert list(res.index) == ["A", "B", "C"]
    assert res["delta"].to_dict() == pytest.approx({q: -ERR[q] for q in "ABC"})
    assert res["identifiable"].all()
    assert res["n_equations"].to_dict() == {"A": 1, "B": 1, "C": 1}


def test_solve_nested_chain_recovers_all_positions():
    ref = _ref()
    segs = _segments(("S1", 0, 70), ("S2", 70, 140), ("S3", 140, 210), ("S4", 210, 280))
    res = to.solve(to.build_equations(ref, _ha(ref, BED_EXP), segs, BED)).set_index("position")
    assert res["delta"].to_dict() == pytest.approx({q: -ERR[q] for q in ["S1", "S2", "S3", "S4"]})


@pytest.mark.parametrize(("step", "offset", "delta_rounded"), [(0.1, 0.6, -0.4), (0.5, 0.5, -0.5)])
def test_solve_applies_current_offsets_and_step(step, offset, delta_rounded):
    sensors = {"e_a": {"A": 1.0}, "e_c": {"C": 1.0}}
    res = _solve_setup(sensors, ("A", 0, 70), ("C", 70, 140), current={"A": 1.0}, step=step)
    a = list(res.loc["A", ["current_offset", "new_offset", "offset", "delta_rounded"]])
    assert a == pytest.approx([1.0, 0.63, offset, delta_rounded])
    assert res.at["C", "current_offset"] == pytest.approx(0.0)


def test_solve_keeps_positions_only_in_current_offsets():
    sensors = {"e_a": {"A": 1.0}}
    res = _solve_setup(sensors, ("A", 0, 70), current={"A": 1.0, "Z": 0.27})
    z = list(res.loc["Z", ["delta", "n_equations", "identifiable", "new_offset", "offset"]])
    assert z == pytest.approx([0, 0, False, 0.27, 0.3])


def test_solve_shift_moves_all_positions():
    sensors = {"e_a": {"A": 1.0}, "e_c": {"C": 1.0}}
    res = _solve_setup(sensors, ("A", 0, 70), ("C", 70, 140), shift=0.3)
    assert res["delta"].to_dict() == pytest.approx({"A": -ERR["A"] + 0.3, "C": -ERR["C"] + 0.3})


def test_solve_flags_jointly_seen_positions_not_identifiable():
    sensors = {"e_ab": {"A": 0.5, "B": 0.5}, "e_c": {"C": 1.0}}
    res = _solve_setup(sensors, ("A", 0, 70), ("C", 70, 140))
    assert res["identifiable"].to_dict() == {"A": False, "B": False, "C": True}
    joint = -(ERR["A"] + ERR["B"]) / 2  # min-norm solution splits evenly
    assert res["delta"].to_dict() == pytest.approx({"A": joint, "B": joint, "C": -ERR["C"]})


# --- main ---

POS_A, POS_B = "Raum Ä", "Zone Ü"


@pytest.fixture
def cli_args(tmp_path):
    def make(extra_sensors=(), extra_assignment=()):
        ref = _ref()
        local = pd.DatetimeIndex(ref.index).tz_convert("Europe/Berlin")
        rows = [f"{t:%d.%m.%Y},{t.hour}:{t.minute:02d},{v:.1f},45" for t, v in zip(local, ref, strict=True)]
        errors = {POS_A: ERR["A"], POS_B: ERR["B"]}
        expansions = {"sensor.a": {POS_A: 1}, "sensor.b": {POS_B: 1}, "sensor.ab": {POS_A: 0.5, POS_B: 0.5}}
        ha_rows = ["entity_id,state,last_changed", "sensor.other,unknown,2026-12-10T06:00:00.000Z"]
        ha_rows += [
            f"{e},{v:.3f},{t:%Y-%m-%dT%H:%M:%S}.000Z"
            for e, s in _ha(ref, expansions, errors).items()
            for t, v in s.items()
        ]
        sensors = ["entity_id,component,weight", f"sensor.a,{POS_A},1", "sensor.ab,sensor.a,1", f"sensor.ab,{POS_B},1"]
        assignment = [
            "10.12.2026,8:00,START",
            f"10.12.2026,9:10,{POS_A}",
            "10.12.2026,9:20,-",
            f"10.12.2026,10:30,{POS_B}",
        ]
        files = {
            "--temppro": _write(tmp_path / "TempPro.csv", TEMPPRO_HEAD + ["10.12.2026,6:59,-,-"] + rows),
            "--ha": _write(tmp_path / "history.csv", ha_rows, bom=False),
            "--sensors": _write(tmp_path / "sensors.csv", sensors + list(extra_sensors)),
            "--assignment": _write(tmp_path / "Assignment.csv", assignment + list(extra_assignment)),
        }
        return [str(x) for k, v in files.items() for x in (k, v)]

    return make


def _offsets(out):
    return pd.read_csv(out / "offsets.csv", encoding="utf-8-sig").set_index("position")


def test_main_writes_outputs(tmp_path, cli_args):
    out = tmp_path / "out"
    assert to.main(cli_args() + ["--out", str(out)]) == 0
    assert (out / "plot.png").stat().st_size > 0
    res = _offsets(out)
    assert res["delta"].to_dict() == pytest.approx({POS_A: -ERR["A"], POS_B: -ERR["B"]})
    assert res["n_equations"].to_dict() == {POS_A: 1, POS_B: 1}
    seg = pd.read_csv(out / "segments.csv", encoding="utf-8-sig")
    assert list(seg.columns) == SEGMENT_COLS
    assert list(zip(seg["segment"], seg["position"], seg["entity"], strict=True)) == [
        (1, POS_A, "sensor.a"),
        (2, POS_B, "sensor.ab"),
    ]


def test_main_plot_width_scales_with_px_per_hour_and_is_capped(tmp_path, cli_args):
    def width(*opts):
        out = tmp_path / "_".join(opts)
        assert to.main(cli_args() + ["--out", str(out), "--dpi", "50", *opts]) == 0
        return plt.imread(out / "plot.png").shape[1]

    assert width("--px-per-hour", "2000") > width("--px-per-hour", "1000") > 16 * 50
    with pytest.warns(UserWarning, match="capped"):
        assert width("--px-per-hour", "1000000") == to.MAX_PX


def test_main_works_without_matplotlib(tmp_path, cli_args, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    importlib.reload(to)
    out = tmp_path / "out"
    with pytest.warns(UserWarning, match="plot skipped"):
        assert to.main(cli_args() + ["--out", str(out)]) == 0
    assert (out / "offsets.csv").exists() and not (out / "plot.png").exists()
    assert to.main(cli_args() + ["--out", str(tmp_path / "np"), "--no-plot"]) == 0


def test_main_writes_utf8_sig_offsets_readable_as_current(tmp_path, cli_args):
    assert to.main(cli_args() + ["--out", str(tmp_path / "o1")]) == 0
    assert (tmp_path / "o1" / "offsets.csv").read_bytes().startswith(BOM.encode())
    first = _offsets(tmp_path / "o1")
    args = cli_args() + ["--out", str(tmp_path / "o2"), "--offsets", str(tmp_path / "o1" / "offsets.csv")]
    assert to.main(args) == 0
    second = _offsets(tmp_path / "o2")
    assert second["current_offset"].to_dict() == pytest.approx(first["offset"].to_dict())
    assert second.loc[POS_A, "current_offset"] == pytest.approx(-0.4)
    assert second["new_offset"].to_dict() == pytest.approx((first["offset"] + second["delta"]).to_dict())


@pytest.mark.parametrize(
    ("extra", "name"),
    [
        ({"extra_sensors": ["sensor.missing,Pos X,1"]}, "sensor.missing"),
        ({"extra_assignment": ["10.12.2026,11:40,Pos Y"]}, "Pos Y"),
    ],
    ids=["entity_without_ha_data", "position_not_in_sensors"],
)
def test_main_warns_about_unmatched_names(tmp_path, cli_args, extra, name):
    with pytest.warns(UserWarning, match=name):
        assert to.main(cli_args(**extra) + ["--out", str(tmp_path / "out")]) == 0
