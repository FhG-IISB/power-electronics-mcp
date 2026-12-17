"""Robust SPICE variant of the device models: C(v) = dQ/dv instead of Q(v), reverse conduction as a softplus source.
lib_robust(part, outdir) → path of the derived .lib (originals in models/devices remain unchanged)."""

import re
from pathlib import Path

import numpy as np

from power_electronics_mcp.modules.common import paths


def lib_robust(part, outdir, gate_diode=False):
    txt = (paths.semi(part) / "models/own.lib").read_text()
    m = re.search(
        r"\.model DBODY_\w+ D\(IS=([\d.e+-]+) N=([\d.e+-]+) RS=([\d.e+-]+)", txt
    )
    Is, Nn, Rs = (float(x) for x in m.groups())
    V0 = Nn * 0.02585 * np.log(10.0 / Is)
    Vs = 0.05
    txt = re.sub(
        r"Dbody .*\n",
        f"Brev si di I={{{Vs}/{Rs:.4e}*ln(1+exp((V(si,di)-{V0:.4f})/{Vs}))}}\n",
        txt,
    )
    txt = re.sub(r"\.model DBODY.*\n", "", txt)
    num = r"([\d.e+-]+)"

    def to_c(line):
        name, n1, n2, expr = re.match(r"(\S+) (\S+) (\S+) Q='(.*)'", line).groups()
        vx = f"V({n1},{n2})"
        a = float(re.match(num + r"\*\(V\(", expr).group(1))
        terms = re.findall(
            num
            + r"\*0\.5\*\(\(V\([^)]*\)\)-"
            + num
            + r"\*\(\(abs\(\(\(V\([^)]*\)\)-"
            + num,
            expr,
        )
        return (
            f"{name} {n1} {n2} C='{a:.6e}"
            + "".join(f"+{b}*0.5*(1-tanh(({vx}-{c})/{w}))" for b, w, c in terms)
            + "'"
        )

    txt = (
        "\n".join(
            to_c(l) if re.match(r"Cq\w+ \S+ \S+ Q='", l) else l
            for l in txt.splitlines()
        )
        + "\n"
    )
    if gate_diode:
        txt = txt.replace(
            ".ends",
            f"Dgate gi si DGIT_{part}\n.model DGIT_{part} D(IS=2.9e-28 N=2 RS=2)\n.ends",
        )
    out = Path(outdir) / f"{part}_robust.lib"
    out.write_text(txt)
    return out


def lib_scaled(part, outdir, k, gate_diode=False):
    """k parallel devices as one subcircuit: currents and capacitances × k, resistances / k.
    Reverse conduction as overflow-safe softplus."""
    import re as _re

    txt = Path(lib_robust(part, outdir, gate_diode)).read_text()
    name = f"{part}_x{k}"
    txt = _re.sub(rf"\.subckt {part} ", f".subckt {name} ", txt).replace(
        f".ends {part}", f".ends {name}"
    )
    txt = _re.sub(
        r"^(Bch \S+ \S+ I=)\{(.*)\}$",
        lambda m: f"{m.group(1)}{{{k}*({m.group(2)})}}",
        txt,
        flags=_re.MULTILINE,
    )

    def rev(m):
        vs, rs, v0 = float(m.group(1)), float(m.group(2)), float(m.group(3))
        x = f"(V(si,di)-{v0})"
        return (
            f"Brev si di I={{{k}/{rs:.6e}*(max({x},0)+{vs}*ln(1+exp(-abs({x})/{vs})))}}"
        )

    txt = _re.sub(
        r"Brev si di I=\{([\d.e+-]+)/([\d.e+-]+)\*ln\(1\+exp\(\(V\(si,di\)-([\d.e+-]+)\)/[\d.e+-]+\)\)\}",
        rev,
        txt,
    )
    txt = _re.sub(
        r"^(Cq\w+ \S+ \S+ C=)'(.*)'$",
        lambda m: f"{m.group(1)}'{k}*({m.group(2)})'",
        txt,
        flags=_re.MULTILINE,
    )
    txt = _re.sub(
        r"^Cgs (\S+) (\S+) ([\d.e+-]+)$",
        lambda m: f"Cgs {m.group(1)} {m.group(2)} {float(m.group(3)) * k:.5e}",
        txt,
        flags=_re.MULTILINE,
    )
    txt = _re.sub(
        r"^Rleak (\S+) (\S+) ([\d.e+-]+)$",
        lambda m: f"Rleak {m.group(1)} {m.group(2)} {float(m.group(3)) / k:.4e}",
        txt,
        flags=_re.MULTILINE,
    )
    txt = _re.sub(
        r"D\(IS=([\d.e+-]+) N=([\d.e+-]+) RS=([\d.e+-]+)\)",
        lambda m: (
            f"D(IS={float(m.group(1)) * k:.4e} N={m.group(2)} RS={float(m.group(3)) / k:.4g})"
        ),
        txt,
    )
    out = Path(outdir) / f"{name}.lib"
    out.write_text(txt)
    return out, name


VENDOR_IFX = (
    paths.vendor_lib("infineon_coolgan_650v_g5")
    / "original/CoolGaN Transistor 650 V G5 - Spice.lib"
)
VENDOR_EPC = paths.vendor_lib("epc_gan") / "patched/EPCGaNLibrary_ngspice.lib"


def vendor_scaled(part, outdir, k):
    """Vendor model as k parallel devices. Only parameters scaled, model equations unchanged.
    Infineon G5 L1: fpar40 (area) × k, R_s, R_d, R_g, R_m, R_ss / k, L_s, L_d, L_g, L_ss / k; pins drain gate source source_k.
    EPC: Wg × k, rpara, rg_value / k; pins gatein drainin sourcein.  Returns: (path, subcircuit name, pin order)."""
    import re as _re

    outdir = Path(outdir)
    if part.startswith("IGT"):
        lib = outdir / "ifx_g5.lib"
        lib.write_text(
            VENDOR_IFX.read_text(errors="replace")
        )  # copy without spaces in the path
        txt = lib.read_text()
        m = _re.search(rf"\.SUBCKT {part}_L1 .*?\.ENDS", txt, _re.DOTALL)
        body = m.group(0)
        name = f"{part}_L1_x{k}"
        body = body.replace(f".SUBCKT {part}_L1 ", f".SUBCKT {name} ")

        def pdiv(b, key):
            return _re.sub(
                rf"\b{key}=([\d.Ee+-]+)",
                lambda q: f"{key}={float(q.group(1)) / k:.6g}",
                b,
                count=1,
            )

        for key in ("Ls", "Ld", "Lg", "Rs", "Rgext", "Rd", "Rm", "Lss", "Rss"):
            body = pdiv(body, key)
        body = _re.sub(
            r"\.PARAM fpar40=([\d.Ee+-]+)",
            lambda q: f".PARAM fpar40={float(q.group(1)) * k:.6g}",
            body,
        )
        out = outdir / f"{name}.lib"
        out.write_text(
            body + "\n"
        )  # Bibliothek ifx_g5.lib separat und nur einmal einbinden
        return out, name, "d g s sk"
    m = _re.search(
        rf"\.subckt {part} .*?\.ends",
        VENDOR_EPC.read_text(errors="replace"),
        _re.DOTALL | _re.IGNORECASE,
    )
    body = m.group(0)
    name = f"{part}_V_x{k}"
    body = _re.sub(rf"\.subckt {part} ", f".subckt {name} ", body, flags=_re.IGNORECASE)
    body = _re.sub(
        r"\bWg=([\d.Ee+-]+)", lambda q: f"Wg={float(q.group(1)) * k:.6g}", body, count=1
    )
    body = _re.sub(
        r"\brpara=([\d.Ee+-]+)",
        lambda q: f"rpara={float(q.group(1)) / k:.6g}",
        body,
        count=1,
    )
    body = _re.sub(
        r"\brg_value=([\d.Ee+-]+)",
        lambda q: f"rg_value={float(q.group(1)) / k:.6g}",
        body,
        count=1,
    )
    out = outdir / f"{name}.lib"
    out.write_text(body + "\n")
    return out, name, "g d s"
