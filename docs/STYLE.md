# TempOffset – Style Guide ("compact Python, necessary but not too much docu")

**Lint gate (must pass):** `ruff check .` and `ruff format --check .`
(config in `pyproject.toml`: line-length 120, rules E,F,W,I,UP,B,SIM). Python 3.13.

## Module structure – single `tempoffset.py`, soft budget ~250–350 lines
1. Module docstring: one-line purpose + CLI usage example (`python tempoffset.py --temppro ... --ha ... --assignment ...`).
2. Imports (stdlib, third-party; sorted by ruff `I`). No `from x import *`.
3. Constants (`UPPER_CASE`, e.g. `BOM = "\ufeff"`, `REF_COLOR`).
4. `Equation` dataclass.
5. Readers (`read_*`) → model (`expand`, `build_equations`, `solve`) → outputs (CSV writers, `plot`) → `main`.
6. `if __name__ == "__main__": raise SystemExit(main())`.

## Naming
- `snake_case` functions/variables, `UPPER_CASE` constants, `_leading_underscore` for private helpers.
- Names from the spec/domain: `ref`, `ha`, `segments`, `sensors`, `position`, `entity`, `weights`, `delta`, `offset`.
- Short names (`t`, `y`, `w`, `p`, `e`, `A`, `b`) only where they mirror the spec's math.

## Type hints
- Modern syntax: `list[Path]`, `dict[str, float]`, `X | None`; no `typing.List/Optional/Dict`.
- Required on all public functions (params + return); optional on private helpers and locals.

## Docs & comments
- Public functions: one-line docstring (what, not how). Private helpers: none unless non-obvious.
- Comments only for non-obvious logic: equation math, identifiability test, step-function/as-of semantics, DST handling.
- No commented-out code, no TODOs, no banner/section-divider comment blocks beyond a single `# --- readers ---` style line.

## pandas / numpy idioms
- Vectorized ops; no `iterrows`/row loops over data. Loops over segments/equations/entities are fine.
- `pd.merge_asof` / `reindex(method="ffill")` for as-of lookup; `pd.to_datetime(..., utc=True)`; `tz_localize(tz,
  ambiguous="NaT", nonexistent="NaT")`; `scipy`-free trimmed mean via sorted numpy slice.
- Don't mutate inputs; return new objects. Prefer `df.assign`/method chains when they stay readable.

## Error handling
- Invalid input/config → `ValueError` with a clear message naming file/entity/line (e.g. `f"cycle in sensors: {path}"`).
- Recoverable data issues (duplicate disagreement, too few points, unknown entity) → `warnings.warn(...)`.
- No bare `except`, no swallowing exceptions.

## General
- No dead code, no speculative parameters, no over-abstraction; no classes except the `Equation` dataclass.
- f-strings only; `pathlib.Path` for all paths; `argparse` for CLI (defaults per spec, `--help` meaningful).
- No `print` except console output in `main`. Max line length 120.

## Tests (`tests/`)
- pytest, plain functions; synthetic inputs written to `tmp_path` (small CSV strings incl. BOM cases), no real data.
- One behavior per test, descriptive names (`test_read_ha_keeps_last_duplicate`); `pytest.raises`/`pytest.warns`.
- Assert outcomes (values, warnings, errors), not implementation details; no restating constants/signatures.
- Use `pytest.approx` for floats. Keep the file compact (shared tiny helpers/fixtures OK).

## Review checklist
- [ ] `ruff check` + `ruff format --check` clean; `pytest` green.
- [ ] Public API names/signatures match SPEC exactly; type hints + one-line docstrings present.
- [ ] Module docstring shows CLI usage; comments only where math/semantics are non-obvious.
- [ ] No row loops over data, no dead code, no extra classes, no `print` outside `main`.
- [ ] Errors → `ValueError` with context; data issues → `warnings.warn`.
- [ ] `tempoffset.py` within ~250–350 lines (justify if over).
