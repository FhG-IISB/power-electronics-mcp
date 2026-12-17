"""Sweep data sets for LE-Atlas (study kind "sweep", module of the model viewer tool) + exact selection round trip.

Purpose: the user narrows a large design sweep in the browser (parallel coordinates, Apache ECharts; range filters per axis, min/max
inputs) and hands the choice back as a selection JSON; `read_selection` re-applies the filters in pandas and checks the row ids.
Contract (FORMAT.md, section sweep):
    data file app/data/sweep_<id>.js: window.registerSweep({format: 1, id, title, n, id_col, columns: [col…], data: {key: [values…]}})
    col = {key, label, unit, kind: "num"|"cat", role: "param"|"result"|"objective", log, levels?, tex?, utex?, level_labels?}
    numbers in DISPLAY units, 6 significant digits; categorical columns as integer codes into `levels`.
    selection JSON: {format: 1, sweep_id, tool, created, n, filters: {key: [lo, hi]} | {key: {"in": [level…]}}, ids: [row id…] | null}
Round trip verified: exact 316/316 rows (headless Firefox), user selections of 8 and 41 designs read without rework;
10⁵ rows: build 0.84 s.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Col:
    key: str
    label: str
    unit: str = ""
    scale: float = 1.0  # SI value × scale = display value
    role: str = "param"  # param | result | objective
    log: bool = False
    kind: str = "num"  # num | cat
    levels: list = field(default_factory=list)
    tex: str = ""  # symbol in TeX (KaTeX in the LE-Atlas), e.g. r"I_\mathrm{rms}"; empty → plain label
    utex: str = ""  # unit in TeX, e.g. r"\mathrm{mW/cm^3}"; empty → plain unit
    level_labels: dict = field(
        default_factory=dict
    )  # categorical display names {raw level: shown}; exports keep raw levels


def display_frame(df: pd.DataFrame, cols: list[Col], id_col: str) -> pd.DataFrame:
    """SI frame → display-unit frame with only the listed columns (+ id). Categorical columns stay as strings."""
    out = pd.DataFrame({id_col: df[id_col].astype(str).values})
    for c in cols:
        if c.kind == "cat":
            out[c.key] = df[c.key].astype(str).values
        else:
            out[c.key] = df[c.key].astype(float).values * c.scale
    return out


def write_sweep(
    out_dir: Path,
    df: pd.DataFrame,
    cols: list[Col],
    *,
    sweep_id: str,
    title: str,
    description: str = "",
    facts: list | None = None,
    id_col: str = "key",
) -> dict:
    """Write app/data/sweep_<id>.js (window.registerSweep) into out_dir; returns the catalog entry for viewer_data.publish()."""
    dup = df[id_col][df[id_col].duplicated()].unique()
    if len(dup):  # the selection round trip maps ids back to rows: ids must be unique
        raise ValueError(f"{len(dup)} duplicate {id_col} values, e.g. {list(dup[:3])}")
    disp = display_frame(df, cols, id_col)
    data, colspec = {id_col: disp[id_col].tolist()}, []
    for c in cols:
        spec = asdict(c)
        spec.pop("scale")
        if c.kind == "cat":
            levels = sorted(disp[c.key].unique().tolist())
            spec["levels"] = levels
            code = {v: i for i, v in enumerate(levels)}
            data[c.key] = [code[v] for v in disp[c.key]]
        else:
            v = disp[c.key].to_numpy(float)
            data[c.key] = [
                None if not math.isfinite(x) else float(f"{x:.6g}") for x in v
            ]
        colspec.append(spec)
    obj = {
        "format": 1,
        "id": sweep_id,
        "title": title,
        "n": len(disp),
        "id_col": id_col,
        "columns": colspec,
        "data": data,
    }
    path = Path(out_dir) / f"sweep_{sweep_id}.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "window.registerSweep("
        + json.dumps(obj, separators=(",", ":"), allow_nan=False)
        + ");\n"
    )
    return dict(
        kind="sweep",
        id=sweep_id,
        title=title,
        description=description,
        file=path.name,
        n=len(disp),
        size_MB=round(path.stat().st_size / 1e6, 2),
        facts=facts or [("Designs", str(len(disp))), ("Quantities", str(len(cols)))],
        date=time.strftime("%Y-%m-%d"),
    )


def apply_filters(disp: pd.DataFrame, filters: dict) -> pd.Series:
    """Boolean mask of a display-unit frame for a filter dict (inclusive ranges, categorical 'in' sets)."""
    mask = pd.Series(True, index=disp.index)
    for k, f in filters.items():
        if k not in disp:
            raise KeyError(f"filter on unknown column {k!r}")
        if isinstance(f, dict):
            mask &= disp[k].astype(str).isin([str(x) for x in f["in"]])
        else:
            lo, hi = f
            v = disp[k].astype(float)
            # display values were rounded to 6 significant digits in the data file → compare at that precision
            v = v.map(lambda x: float(f"{x:.6g}"))
            if lo is not None:
                mask &= v >= lo
            if hi is not None:
                mask &= v <= hi
    return mask


def read_selection(
    sel: Path | dict | str,
    df: pd.DataFrame,
    cols: list[Col],
    id_col: str = "key",
    strict: bool = True,
) -> pd.DataFrame:
    """Rows of the SI frame `df` chosen in a browser tool.

    `sel`: path to the selection JSON, the JSON text (clipboard paste), or the dict. The filters are re-applied in pandas; if the
    file also carries row ids, both must agree (strict) — this is the exact round-trip check.
    """
    if isinstance(sel, (str, Path)) and Path(str(sel)).exists():
        sel = json.loads(Path(sel).read_text())
    elif isinstance(sel, str):
        sel = json.loads(sel)
    disp = display_frame(df, cols, id_col)
    mask = apply_filters(disp, sel.get("filters", {}))
    ids_f = set(disp.loc[mask, id_col])
    if sel.get("ids") is not None:
        ids_s = set(map(str, sel["ids"]))
        if strict and ids_s != ids_f:
            raise ValueError(
                f"selection ids ({len(ids_s)}) differ from filters re-applied in pandas ({len(ids_f)}): "
                f"only in file {sorted(ids_s - ids_f)[:5]}, only in pandas {sorted(ids_f - ids_s)[:5]}"
            )
    return df[disp[id_col].isin(ids_f).values]


def newest_download(pattern: str = "sweep_selection_*.json") -> Path | None:
    """Newest selection file in the usual download folders (desktop browser or Flatpak)."""
    home = Path.home()
    cands = []
    for d in [home / "Downloads", home / "Download", home / "Herunterladen"]:
        if d.is_dir():
            cands += list(d.glob(pattern))
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def synthetic(
    df: pd.DataFrame, n: int, id_col: str = "key", seed: int = 1
) -> pd.DataFrame:
    """Load-test frame: resample rows with ±5 % jitter on numeric columns (n rows, unique ids)."""
    rng = np.random.default_rng(seed)
    out = df.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    for c in out.columns:
        if c != id_col and pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c] * rng.uniform(0.95, 1.05, len(out))
    out[id_col] = [f"s{i:06d}" for i in range(len(out))]
    return out


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
