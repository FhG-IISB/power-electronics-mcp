"""vischeck core — Finding, Report, mode handling and the check stamp `<file>.vischeck.json`.
Mode (env VISCHECK): "error" (default: error findings raise VischeckError) · "warn" (print only; a project needs a D-xxx for it) · "off".
`allow` = iterable of rule IDs (or "ID:substring") a caller accepts for ONE figure/report; every allowed finding is still printed as info.
"""

import datetime as _dt
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import rules as R

VERSION = "1"


class VischeckError(RuntimeError):
    pass


@dataclass
class Finding:
    id: str
    msg: str
    where: str = ""
    level: str = ""
    allowed: bool = False

    def __post_init__(self):
        if not self.level:
            self.level = R.level(self.id)

    def line(self):
        lv = "allowed" if self.allowed else self.level
        return f"{lv.upper():7s} {self.id:18s} {self.where + ': ' if self.where else ''}{self.msg}"


@dataclass
class Report:
    tool: str
    target: str
    findings: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add(self, rule_id, msg, where=""):
        self.findings.append(Finding(rule_id, msg, where))

    def apply_allow(self, allow):
        for f in self.findings:
            for a in allow or ():
                rid, _, sub = a.partition(":")
                if f.id == rid and (not sub or sub in f.msg or sub in f.where):
                    f.allowed = True

    @property
    def errors(self):
        return [f for f in self.findings if f.level == "error" and not f.allowed]

    @property
    def warnings(self):
        return [f for f in self.findings if f.level == "warn" and not f.allowed]

    @property
    def result(self):
        return "fail" if self.errors else ("warn" if self.warnings else "pass")

    def ids(self, include_allowed=False):
        return sorted({f.id for f in self.findings if include_allowed or not f.allowed})

    def text(self):
        head = f"vischeck {self.tool} {self.result.upper()}: {self.target} ({len(self.errors)} error, {len(self.warnings)} warn)"
        return "\n".join([head] + ["  " + f.line() for f in self.findings])

    def to_dict(self):
        return dict(
            tool=self.tool,
            target=str(self.target),
            result=self.result,
            version=VERSION,
            findings=[asdict(f) for f in self.findings],
            stats=self.stats,
        )


def mode():
    m = os.environ.get("VISCHECK", "error").strip().lower()
    return m if m in ("error", "warn", "off") else "error"


def finish(rep, allow=(), quiet=False):
    """Apply allow-list, print the report (unless pass and quiet) and raise in error mode."""
    rep.apply_allow(allow)
    if not quiet or rep.result != "pass":
        print(rep.text())
    if rep.errors and mode() == "error":
        raise VischeckError(
            rep.text()
            + "\n→ fix it, or accept a single finding with allow=['ID'] (reason in DECISIONS)"
        )
    return rep


def sha256(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(n):
            h.update(chunk)
    return h.hexdigest()


def stamp_path(path):
    p = Path(path)
    return p.with_name(p.name + ".vischeck.json")


def write_stamp(path, rep):
    """Stamp next to the checked output: which check, result, hash of the file. Read by the image-Read hook."""
    p = Path(path)
    d = rep.to_dict()
    d.update(
        file=p.name,
        sha256=sha256(p) if p.exists() else None,
        time=_dt.datetime.now().isoformat(timespec="seconds"),
    )
    stamp_path(p).write_text(json.dumps(d, indent=1, ensure_ascii=False))
    return stamp_path(p)


def read_stamp(path):
    """→ (status, stamp dict|None); status: 'valid' · 'stale' (file changed) · 'fail' · 'missing'."""
    sp = stamp_path(path)
    if not sp.exists():
        return "missing", None
    try:
        d = json.loads(sp.read_text())
    except Exception:
        return "missing", None
    if d.get("sha256") and Path(path).exists() and d["sha256"] != sha256(path):
        return "stale", d
    return ("fail" if d.get("result") == "fail" else "valid"), d
