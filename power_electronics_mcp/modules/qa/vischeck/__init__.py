"""power_electronics_mcp.modules.qa.vischeck — answer "does it overlap / is it cut off / does it collide / is something missing" as TEXT instead of
looking at a self-made picture. Modules: fig (matplotlib), report (Markdown/PDF), geom (CAD/mesh/scene),
atlas (LE-Atlas DOM), sheet (ONE standard picture after the checks passed), core (Report, stamp). CLI: python -m power_electronics_mcp.modules.qa.vischeck -h
"""

from .core import Finding, Report, VischeckError, mode, read_stamp, write_stamp  # noqa: F401
