
"""Promote a raw live-run NDJSON stream to a committed fixture: minify (keep only
assistant text + power-electronics-mcp calls + feeding writes), redact the user home
path, write to the fixture path. Usage: promote_fixture.py <raw.ndjson> <out.ndjson>
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acceptance.checker import _minify_fixture

raw, out = sys.argv[1], sys.argv[2]
text = Path(raw).read_text(encoding="utf-8")
minified = _minify_fixture(text)
minified = minified.replace("/user_data/coelho", "/tmp/scratch").replace(
    "/home/users/coelho", "/tmp/scratch"
)
# normalise any other absolute home forms to /tmp/scratch
minified = re.sub(r"/home/users/[A-Za-z0-9_.-]+", "/tmp/scratch", minified)
Path(out).write_text(minified, encoding="utf-8")
print(f"wrote {out} ({len(minified.splitlines())} lines)")
