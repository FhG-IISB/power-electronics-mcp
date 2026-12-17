"""Switch-cell data sets for LE-Atlas (study kind "switchcell", module of the model viewer tool).

Purpose: find the bottlenecks of a PCB commutation loop — layer-averaged in-plane current density per copper layer and the current
per via, from a harmonic FEM frequency sweep, normalised to 1 A port current; the viewer interpolates continuously in frequency
(complex, linear in log f between the support frequencies) and shows the instantaneous field for a phase angle.
Contract (FORMAT.md, section switchcell):
    app/data/switchcell_<id>.js: window.registerSwitchcell({format: 1, id, title, bbox, raster, freqs, Z, layers, vias, ports, notes})
    raster = {nx, ny, h, x0, y0}  (mm; pixel (i, j) centre = x0 + (i + ½)h, y0 + (j + ½)h; row j = 0 at y0, i.e. bottom)
    layer  = {name, z: [z0, z1], t_mm, n, idx (b64 uint16|uint32: local triangle index + 1 per pixel, 0 = no copper),
              c (b64 f32 2n centroids), area (b64 f32 n, mm²), sigma (b64 f32 n, S/m), J: [b64 f32 4n per frequency]
              (Jx re, Jx im, Jy re, Jy im interleaved per triangle, A/mm² per A)}
    vias   = {n, xy (b64 f32 2n), a (b64 f32 n, mm), I: [b64 f32 2n per frequency] (I_z re, im in A per A, + = upwards),
              sigma? (b64 f32 n, S/m of the modelled bolt)} | null   (viewer colours vias by J_z = I/a² on the layer scale)
    ports  = [{name, label, box: [x0, x1, y0, y1]}];  Z = {R: [Ω], L: [H]} per support frequency (positive f sorted)
  3D view (optional keys): layer.tri (b64 f32 6n: x,y of the 3 corners), vias.z (b64 f32 2n: z0, z1),
    stack = [{name, z0, z1, kind: "cu"|"diel"}] (top → bottom, z ≤ 0 = board), board = [x0, x1, y0, y1],
    models = {name: [{color: [r,g,b], pos: b64 f32 3n, idx: b64 u32 3m}]} (part meshes in model coordinates, mm),
    parts = [{model, x, y, rot180?, rot90?, mirror_x?, label}]  (placement: mirror x → −x, rotate about z (180° + 90°), shift by (x, y)),
    mask = {top: [[x0, x1, y0, y1]], bot: [...]}  solder-mask openings (rectangles inside the board outline; viewer draws the mask with holes)
    bodies = {n, tri (b64 f32 9n: x,y,z of 3 corners, mm), body: [name per face], J: [b64 f32 6n per frequency]
              (Jx re, Jx im, Jy re, Jy im, Jz re, Jz im of the owning FEM element, A/mm² per A)}  exterior faces of the modelled component conductors
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .viewer_data import b64

FORMAT = 1


def raster_for(layers: list[dict], max_px: int = 640, pad: float = 0.5):
    tri = np.concatenate([L["tri"].reshape(-1, 2) for L in layers])
    x0, y0 = tri.min(0) - pad
    x1, y1 = tri.max(0) + pad
    h = max(x1 - x0, y1 - y0) / max_px
    nx, ny = int(np.ceil((x1 - x0) / h)), int(np.ceil((y1 - y0) / h))
    return dict(nx=nx, ny=ny, h=float(h), x0=float(x0), y0=float(y0))


def index_raster(tri: np.ndarray, r: dict) -> np.ndarray:
    """Pixel → local triangle index + 1 (0 = outside copper). tri: (n, 3, 2) mm. Exact point location (matplotlib TriFinder)."""
    from matplotlib.tri import Triangulation

    pts, inv = np.unique(np.round(tri.reshape(-1, 2), 9), axis=0, return_inverse=True)
    T = Triangulation(pts[:, 0], pts[:, 1], inv.reshape(-1, 3))
    xs = r["x0"] + (np.arange(r["nx"]) + 0.5) * r["h"]
    ys = r["y0"] + (np.arange(r["ny"]) + 0.5) * r["h"]
    X, Y = np.meshgrid(xs, ys)  # row j = y index (bottom first)
    k = T.get_trifinder()(X.ravel(), Y.ravel())
    return (k + 1).astype(np.int64)


def write_switchcell(
    out_dir: Path,
    sid: str,
    title: str,
    *,
    layers: list[dict],
    freqs,
    Z: dict,
    vias: dict | None = None,
    ports: list | None = None,
    description: str = "",
    facts: list | None = None,
    notes: str = "",
    max_px: int = 640,
    stack: list | None = None,
    board=None,
    models: dict | None = None,
    parts: list | None = None,
    mask: dict | None = None,
    bodies: dict | None = None,
    thermal: dict | None = None,
    solids: list | None = None,
    gate: dict | None = None,
) -> dict:
    """layers: [{name, z0, z1, tri (n,3,2) mm, sigma (n,) S/m, J (nf, n, 2) complex A/mm² per 1 A port current}];
    vias: {xy (m,2), a (m,), I (nf, m) complex A per A} or None; Z: {R: (nf,), L: (nf,)}. Returns the catalog entry.
    Thermal data sets: thermal = {sub, table: [[label, text]], zth: {t, curves: [{name, Z}]}} switches the viewer to the
    static quantity "temp"; layer["T"] (n,) °C per triangle, vias["T"] (m,), solids = [{name, label, color (rgb 0–255), tri (k,3,3) mm,
    T (k,3) °C per vertex (NaN = not modelled)}]. Use one dummy frequency with J = 0 (freqs [1.0], Z R/L [1.0])."""
    freqs = np.asarray(freqs, float)
    assert np.all(np.diff(freqs) > 0), "frequencies must be ascending"
    nf = len(freqs)
    r = raster_for(layers, max_px)
    Ls = []
    for L in layers:
        tri = np.asarray(L["tri"], float)
        n = len(tri)
        J = np.asarray(L["J"])
        assert J.shape == (nf, n, 2), (J.shape, nf, n)
        idx = index_raster(tri, r)
        dt = np.uint16 if n < 65535 else np.uint32
        c = tri.mean(1)
        x, y = tri[..., 0], tri[..., 1]
        area = 0.5 * np.abs(
            (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
            - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        )
        Jl = []
        for k in range(
            1 if thermal is not None else nf
        ):  # thermal: J ≡ 0 → stored once, the viewer reuses it per support point
            q = np.empty((n, 4))
            q[:, 0], q[:, 1] = J[k, :, 0].real, J[k, :, 0].imag
            q[:, 2], q[:, 3] = J[k, :, 1].real, J[k, :, 1].imag
            Jl.append(b64(q.ravel(), np.float32))
        Ls.append(
            dict(
                name=L["name"],
                z=[float(L["z0"]), float(L["z1"])],
                t_mm=float(L["z1"] - L["z0"]),
                n=n,
                idx=b64(idx, dt),
                idx_dtype="uint16" if dt is np.uint16 else "uint32",
                c=b64(c.ravel(), np.float32),
                area=b64(area, np.float32),
                sigma=b64(L["sigma"], np.float32),
                J=Jl,
                tri=b64(tri.ravel(), np.float32),
            )
        )
        if "T" in L:  # (n,) or (n_support, n)
            Ls[-1]["T"] = _tb64(L["T"])
        if L.get("diel"):
            Ls[-1]["diel"] = True
            Ls[-1]["label"] = L.get("label", L["name"])
    V = None
    if vias is not None and len(vias["a"]):
        I = np.asarray(vias["I"])
        m = len(vias["a"])
        assert I.shape == (nf, m)
        V = dict(
            n=m,
            xy=b64(np.asarray(vias["xy"]).ravel(), np.float32),
            a=b64(vias["a"], np.float32),
            I=[
                b64(np.stack([I[k].real, I[k].imag], 1).ravel(), np.float32)
                for k in range(1 if thermal is not None else nf)
            ],
        )
        if (
            "sigma" in vias
        ):  # σ of the via model (bolt σ_eff) → viewer J_z and loss density
            V["sigma"] = b64(np.asarray(vias["sigma"], float), np.float32)
        if "z" in vias:
            V["z"] = b64(np.asarray(vias["z"], float).ravel(), np.float32)
        if "T" in vias:
            V["T"] = _tb64(vias["T"])
    B = None
    if bodies is not None and len(bodies["tri"]):
        Jb = np.asarray(bodies["J"])
        m = len(bodies["tri"])
        assert Jb.shape == (nf, m, 3), (Jb.shape, nf, m)
        B = dict(
            n=m,
            tri=b64(np.asarray(bodies["tri"], float).ravel(), np.float32),
            body=[str(x) for x in bodies["body"]],
            J=[
                b64(
                    np.stack(
                        [
                            Jb[k, :, 0].real,
                            Jb[k, :, 0].imag,
                            Jb[k, :, 1].real,
                            Jb[k, :, 1].imag,
                            Jb[k, :, 2].real,
                            Jb[k, :, 2].imag,
                        ],
                        1,
                    ).ravel(),
                    np.float32,
                )
                for k in range(1 if thermal is not None else nf)
            ],
        )
        if "T" in bodies:  # thermal data sets: temperature per face (°C)
            B["T"] = _tb64(bodies["T"])
    obj = dict(
        format=FORMAT,
        id=sid,
        title=title,
        raster=r,
        freqs=freqs.tolist(),
        Z={"R": [float(v) for v in Z["R"]], "L": [float(v) for v in Z["L"]]},
        layers=Ls,
        vias=V,
        ports=ports or [],
        notes=notes,
        stack=stack or [],
        board=list(map(float, board)) if board is not None else None,
        models={
            k: [
                dict(
                    color=list(map(int, m["color"])),
                    pos=b64(np.asarray(m["pos"]).ravel(), np.float32),
                    idx=b64(np.asarray(m["idx"]).ravel(), np.uint32),
                )
                for m in ms
            ]
            for k, ms in (models or {}).items()
        },
        parts=parts or [],
        bodies=B,
        mask={
            k: [list(map(float, b)) for b in (mask or {}).get(k, [])]
            for k in ("top", "bot")
        },
    )
    if thermal is not None:
        thermal = dict(thermal)
        vol = thermal.pop("vol", None)
        obj["thermal"] = thermal
        if (
            vol is not None
        ):  # cell volume for section faces: x, y, z lines (mm), body id per cell (uint8,
            obj["vol"] = dict(
                x=b64(vol["x"], np.float32),
                y=b64(vol["y"], np.float32),
                z=b64(vol["z"], np.float32),  # 255 = none),
                body=b64(np.asarray(vol["body"]).ravel(), np.uint8),
                names=vol["names"],
                colors=vol["colors"],  # T per cell
                T=_tb64(vol["T"]),
            )  # (C order (nx, ny, nz)), one per support point
        obj["solids"] = [
            dict(
                name=sd["name"],
                label=sd.get("label", sd["name"]),
                color=list(map(int, sd.get("color", (169, 178, 188)))),
                board=bool(
                    sd.get("board", False)
                ),  # board solid: per-vertex z follows the dielectric stretch
                ztop=float(np.nanmax(np.asarray(sd["tri"])[..., 2])),
                pos=b64(np.asarray(sd["tri"], float).ravel(), np.float32),
                T=_tb64(sd["T"]),
            )
            for sd in (solids or [])
        ]
    if gate is not None:
        gLs = []
        for gL in gate.get("layers", []):
            gtri = np.asarray(gL["tri"], float)
            gn = len(gtri)
            gJ = np.asarray(gL["J"])
            assert gJ.shape == (gn, 2), (gJ.shape, gn)
            gidx = index_raster(gtri, r)
            gdt = np.uint16 if gn < 65535 else np.uint32
            gq = np.empty((gn, 4))
            gq[:, 0], gq[:, 1] = gJ[:, 0].real, gJ[:, 0].imag
            gq[:, 2], gq[:, 3] = gJ[:, 1].real, gJ[:, 1].imag
            gLs.append(
                dict(
                    name=gL["name"],
                    z=[float(gL["z0"]), float(gL["z1"])],
                    n=gn,
                    idx=b64(gidx, gdt),
                    idx_dtype="uint16" if gdt is np.uint16 else "uint32",
                    tri=b64(gtri.ravel(), np.float32),
                    J=b64(gq.ravel(), np.float32),
                )
            )
        gV = None
        if gate.get("vias") and len(gate["vias"]["a"]):
            gv = gate["vias"]
            gm = len(gv["a"])
            gI = np.asarray(gv["I"])
            gV = dict(
                n=gm,
                xy=b64(np.asarray(gv["xy"], float).ravel(), np.float32),
                a=b64(np.asarray(gv["a"], float), np.float32),
                z=b64(np.asarray(gv["z"], float).ravel(), np.float32),
                I=b64(np.stack([gI.real, gI.imag], 1).ravel(), np.float32),
            )
        gB = None
        if gate.get("bodies") and len(gate["bodies"]["tri"]):
            gb = gate["bodies"]
            gm = len(gb["tri"])
            gJb = np.asarray(gb["J"])
            gB = dict(
                n=gm,
                tri=b64(np.asarray(gb["tri"], float).ravel(), np.float32),
                J=b64(
                    np.stack(
                        [
                            gJb[:, 0].real,
                            gJb[:, 0].imag,
                            gJb[:, 1].real,
                            gJb[:, 1].imag,
                            gJb[:, 2].real,
                            gJb[:, 2].imag,
                        ],
                        1,
                    ).ravel(),
                    np.float32,
                ),
            )
        obj["gate"] = dict(
            label=str(gate.get("label", "Gate current path")),
            I_peak_A=float(gate.get("I_peak_A", 1.0)),
            L_nH=float(gate.get("L_nH", 0.0)),
            R_mOhm=float(gate.get("R_mOhm", 0.0)),
            layers=gLs,
            vias=gV,
            bodies=gB,
            arrows=gate.get("arrows", []),
        )
    kind, reg = (
        ("thermal", "registerThermal")
        if thermal is not None
        else ("switchcell", "registerSwitchcell")
    )
    path = Path(out_dir) / f"{kind}_{sid}.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"window.{reg}("
        + json.dumps(obj, separators=(",", ":"), allow_nan=False)
        + ");\n"
    )  # NaN only inside b64
    fct = facts or [
        ("L @ " + _ff(freqs[0]), f"{Z['L'][0] * 1e9:.2f} nH".replace(".", ",")),
        ("L @ " + _ff(freqs[-1]), f"{Z['L'][-1] * 1e9:.2f} nH".replace(".", ",")),
        ("Frequencies", f"{nf} ({_ff(freqs[0])} … {_ff(freqs[-1])})"),
    ]
    if thermal is not None and facts is None:
        fct = [tuple(r) for r in thermal.get("table", [])[:5]]
    extra = (
        {
            "axis": {
                k: thermal["axis"][k]
                for k in ("name", "unit", "anim")
                if k in thermal["axis"]
            }
        }
        if thermal is not None and thermal.get("axis")
        else {}
    )
    return dict(
        kind=kind,
        id=sid,
        title=title,
        description=description,
        file=path.name,
        thermal=thermal is not None,
        **extra,
        size_MB=round(path.stat().st_size / 1e6, 2),
        facts=fct,
        date=time.strftime("%Y-%m-%d"),
    )


def _tb64(T):
    """Temperature field(s): one array → one b64 string; 2D (n_support, n) or list → list of b64 strings (parameter axis)."""
    if isinstance(T, (list, tuple)) or np.asarray(T).ndim == 2:
        return [b64(np.asarray(t, float).ravel(), np.float32) for t in T]
    return b64(np.asarray(T, float).ravel(), np.float32)


def _ff(f):
    return f"{f / 1e6:g} MHz" if f >= 1e6 else f"{f / 1e3:g} kHz"


def interp_logf(freqs, J, f):
    """Reference implementation of the viewer interpolation (complex, linear in log f, clamped) — used by the hold-out check."""
    freqs = np.asarray(freqs, float)
    lf = np.log(freqs)
    x = np.log(f)
    k = int(np.clip(np.searchsorted(lf, x) - 1, 0, len(freqs) - 2))
    t = float(np.clip((x - lf[k]) / (lf[k + 1] - lf[k]), 0, 1))
    return (1 - t) * J[k] + t * J[k + 1]
