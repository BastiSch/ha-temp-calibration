import importlib.util
from pathlib import Path

import pandas as pd
import pytest

import tempoffset as to

_spec = importlib.util.spec_from_file_location(
    "make_example", Path(__file__).parents[1] / "examples" / "make_example.py"
)
assert _spec and _spec.loader
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)


def test_example_data_recovers_injected_errors(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    example.write(data)
    files = {"--temppro": "TempPro.csv", "--ha": "history.csv", "--assignment": "Assignment.csv"}
    args = [x for opt, name in (files | {"--sensors": "sensors.csv"}).items() for x in (opt, str(data / name))]
    assert to.main([*args, "--out", str(out), "--no-plot"]) == 0
    res = pd.read_csv(out / "offsets.csv", encoding="utf-8-sig").set_index("position")
    assert res["delta"].to_dict() == pytest.approx({p: -e for p, e in example.ERRORS.items()}, abs=0.02)
    assert res["identifiable"].all()
    assert not pd.read_csv(out / "segments.csv", encoding="utf-8-sig")["homogeneity"].any()


def test_committed_example_data_is_up_to_date(tmp_path):
    example.write(tmp_path)
    committed = Path(__file__).parents[1] / "examples" / "data"
    for f in tmp_path.iterdir():
        assert f.read_bytes() == (committed / f.name).read_bytes(), f"regenerate examples/data ({f.name} differs)"
