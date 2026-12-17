"""vischeck.atlas — check LE-Atlas pages (or any offline HTML page) in headless Firefox as TEXT instead of screenshots.
Checks (from the original test corpus: cut start button, axis titles over a tick, colour bar with only its maximum, map almost white,
',0' on integers in the sweep tab, inline-comment JS error, vias twice the board thickness). Needs firefox + marionette-driver
(uv add --dev marionette-driver); without them the check reports ATLAS-UNCHECKED (warn) and does not fail.
Checks: page error (#loading), overlapping texts (DOM text ranges + ECharts canvas texts via zrender, confirmed with elementFromPoint),
texts/buttons cut off by overflow-hidden containers or the window, truncated texts, colour bars with < 2 ticks, useless decimals,
(almost) uniform 2D canvases, and the 3D scene graph of modules exposing build3D (switchcell, thermal): NaN, vias/copper outside the
layer stack, outliers. WebGL itself is not rendered headless — effects of the renderer (clipping, transparency) stay untested.
Use:
  from power_electronics_mcp.modules.qa.vischeck import atlas as va
  rep = va.check_atlas("view")                       # landing page + every catalog entry (#kind/id)
  rep = va.check_page("view/index.html", route="#switchcell/V1")
  python -m power_electronics_mcp.modules.qa.vischeck atlas view [--route '#sweep/x']
power_electronics_mcp.modules.delivery.viz.viewer_data.publish() runs check_atlas after writing the bundle (stamp view/index.html.vischeck.json).
"""

import json
import re
import time
from pathlib import Path

from . import rules as R
from .core import Finding, Report, finish, write_stamp

COLLECT_JS = r"""
const SEL = arguments[0];
const nogl = document.getElementById('loading');
if (nogl && /^WebGL/.test(nogl.textContent.trim())) nogl.style.display = 'none';      // headless has no WebGL: notice is an artefact here
const out = {texts: [], ctrl: [], clipped: [], trunc: [], cbars: [], canv: [], err: null, groups: [], inputs: []};
const visEl = el => el && el.checkVisibility ? el.checkVisibility({opacityProperty: true, visibilityProperty: true}) : !!(el && el.offsetParent);
const path = el => { const p = []; for (let e = el; e && e.nodeType === 1 && p.length < 4; e = e.parentElement)
  p.unshift(e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') + (e.classList.length ? '.' + [...e.classList].slice(0, 2).join('.') : '')); return p.join('>'); };
let nid = 0; const idOf = el => el.__vc || (el.__vc = ++nid);
const clipAnc = el => { const a = []; for (let e = el.parentElement; e && e !== document.documentElement; e = e.parentElement) {
  const s = getComputedStyle(e); if (/(hidden|clip)/.test(s.overflowX + s.overflowY)) a.push(e); } return a; };
const viewAnc = el => { const a = []; for (let e = el.parentElement; e && e !== document.documentElement; e = e.parentElement) {
  const s = getComputedStyle(e); if (/(hidden|clip|auto|scroll)/.test(s.overflowX + s.overflowY)) a.push(e); } return a; };
const inScroller = el => { for (let e = el.parentElement; e && e !== document.documentElement; e = e.parentElement) {
  const s = getComputedStyle(e); if (/(auto|scroll)/.test(s.overflowX + s.overflowY) && (e.scrollHeight > e.clientHeight + 1 || e.scrollWidth > e.clientWidth + 1)) return true; } return false; };
const visPart = (el, r) => { let [l, t, rr, b] = r; for (const a of viewAnc(el)) { const q = a.getBoundingClientRect();
  l = Math.max(l, q.left); t = Math.max(t, q.top); rr = Math.min(rr, q.right); b = Math.min(b, q.bottom); }
  return rr - l > 0.5 && b - t > 0.5 ? [l, t, rr, b] : null; };
const katexSeen = new Set();
const W = innerWidth, H = innerHeight;
const scrollX_ = document.documentElement.scrollWidth > W + 1, scrollY_ = document.documentElement.scrollHeight > H + 1;
const checkClip = (el, r, label) => {
  for (const a of clipAnc(el)) { const q = a.getBoundingClientRect();
    const over = Math.max(q.left - r.left, q.top - r.top, r.right - q.right, r.bottom - q.bottom);
    const inside = r.right > q.left && r.left < q.right && r.bottom > q.top && r.top < q.bottom;
    if (inside && over > 0) { out.clipped.push({id: idOf(el), t: label, over, by: path(a), path: path(el)}); return; } }
  const ov = Math.max(-r.left, -r.top, r.right - W, r.bottom - H);
  const inV = r.right > 0 && r.left < W && r.bottom > 0 && r.top < H;
  if (inV && ov > 0 && !((r.right > W || r.left < 0) && scrollX_) && !((r.bottom > H || r.top < 0) && scrollY_) && !inScroller(el))
    out.clipped.push({id: idOf(el), t: label, over: ov, by: 'window', path: path(el)}); };
const tw = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); let n;
while ((n = tw.nextNode())) { const t = n.textContent.trim(); if (!t) continue; const p = n.parentElement;
  if (!p || ['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEXTAREA', 'OPTION'].includes(p.tagName) || !visEl(p)) continue;
  const kx = p.closest('.katex');
  if (kx) { if (katexSeen.has(kx)) continue; katexSeen.add(kx);      // a formula is one text unit (accents overlap letters on purpose)
    const rr = [...kx.getClientRects()].map(r => visPart(kx, [r.left, r.top, r.right, r.bottom])).filter(Boolean);
    if (rr.length) out.texts.push({id: idOf(kx), t: kx.textContent.trim().slice(0, 60), rects: rr, path: path(kx)});
    continue; }
  const rg = document.createRange(); rg.selectNodeContents(n);
  const rs = [...rg.getClientRects()].filter(r => r.width > 0.5 && r.height > 0.5); if (!rs.length) continue;
  const vr = rs.map(r => visPart(p, [r.left, r.top, r.right, r.bottom])).filter(Boolean);
  if (vr.length) out.texts.push({id: idOf(p), t: t.slice(0, 60), rects: vr, path: path(p)});
  const u = rs.reduce((a, r) => [Math.min(a[0], r.left), Math.min(a[1], r.top), Math.max(a[2], r.right), Math.max(a[3], r.bottom)], [1e9, 1e9, -1e9, -1e9]);
  checkClip(p, {left: u[0], top: u[1], right: u[2], bottom: u[3]}, t.slice(0, 40));
  const s = getComputedStyle(p);
  if (p.scrollWidth > p.clientWidth + 1 && /(hidden|clip)/.test(s.overflowX) && (s.textOverflow === 'ellipsis' || s.whiteSpace === 'nowrap'))
    out.trunc.push({id: idOf(p), t: t.slice(0, 50), path: path(p), need: p.scrollWidth, have: p.clientWidth});
  if (/^[−\-+]?\d+(?:[.,]\d+)?(?:\s*[%a-zA-Zµ°Ω/²³]*)?$/.test(t)) out.groups.push({g: path(p.parentElement || p), t}); }
for (const el of document.querySelectorAll('button, input, select, a[href], label')) { if (!visEl(el)) continue;
  const r = el.getBoundingClientRect(); if (r.width < 1 || r.height < 1) continue;
  checkClip(el, r, (el.innerText || el.value || el.placeholder || el.tagName).trim().slice(0, 40));
  if (el.tagName === 'INPUT') for (const v of [el.placeholder, el.value]) if (v && /^[−\-+]?\d+(?:[.,]\d+)?$/.test(v.trim())) out.groups.push({g: 'inputs:' + path(el.closest('form, fieldset, div') || el), t: v.trim()}); }
for (const c of document.querySelectorAll(SEL)) { if (!visEl(c)) continue;
  const nums = [...c.querySelectorAll('*')].filter(e => !e.children.length && visEl(e)).map(e => e.textContent.trim()).filter(t => /\d/.test(t) && /^[−\-+]?[\d.,eE−\-+ ×^⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+$/.test(t));
  out.cbars.push({path: path(c), n: new Set(nums).size, nums: nums.slice(0, 8)}); }
for (const c of document.querySelectorAll('canvas')) { if (!visEl(c) || c.width < 8 || c.height < 8) continue;
  if (c.hasAttribute('data-zr-dom-id') || c.closest('[_echarts_instance_]')) continue;
  let ctx = null; try { ctx = c.getContext('2d', {willReadFrequently: true}); } catch (e) {}
  if (!ctx) continue; let d; try { d = ctx.getImageData(0, 0, c.width, c.height).data; } catch (e) { continue; }
  const bins = new Map(); let painted = 0; const step = Math.max(1, Math.floor(d.length / 4 / 40000));
  for (let i = 0; i < d.length; i += 4 * step) { if (d[i + 3] < 16) continue; painted++;
    const k = (d[i] >> 4) * 256 + (d[i + 1] >> 4) * 16 + (d[i + 2] >> 4); bins.set(k, (bins.get(k) || 0) + 1); }
  const top = painted ? Math.max(...bins.values()) / painted : 0, samples = Math.ceil(d.length / 4 / step);
  out.canv.push({path: path(c), w: c.width, h: c.height, painted, top, cover: painted / samples}); }
const ld = document.getElementById('loading');
if (ld && visEl(ld) && /^(Error|File)/.test(ld.textContent.trim())) out.err = ld.textContent.trim().slice(0, 300);
let chartNo = -1;
if (window.echarts) for (const dom of document.querySelectorAll('[_echarts_instance_]')) { chartNo++; if (!visEl(dom)) continue;
  const inst = echarts.getInstanceByDom(dom); if (!inst) continue; const o = dom.getBoundingClientRect();
  const DL = inst.getZr().storage.getDisplayList(true);
  const opaque = f => f && f !== 'none' && f !== 'transparent' && !(typeof f === 'string' && /rgba\([^)]*,\s*0(\.0+)?\)$/.test(f));
  DL.forEach((el, order) => { const st = el.style || {}; if (el.invisible || el.ignore) return;
    let b = el.getBoundingRect().clone(); if (el.transform) b.applyTransform(el.transform);
    const r = [o.left + b.x, o.top + b.y, o.left + b.x + b.width, o.top + b.y + b.height];
    if (!st.text) { if (opaque(st.fill) && b.width * b.height > 50 && !/^(line|polyline)$/.test(el.type)) (out.fills = out.fills || []).push({path: path(dom), order, r, type: el.type}); return; }
    out.texts.push({id: 'ec' + (++nid), t: String(st.text).slice(0, 60), rects: [r], path: path(dom) + ' (echarts)', canvas: true, order, chart: path(dom), chartNo});
    if (/^[−\-+]?\d+(?:[.,]\d+)?$/.test(String(st.text).trim())) out.groups.push({g: path(dom) + ' echarts', t: String(st.text).trim()}); }); }
return out;
"""

TOP_JS = r"""
const P = arguments[0], res = [];
for (const [x, y, a, b] of P) { const e = document.elementFromPoint(x, y); let hit = null;
  for (let q = e; q; q = q.parentElement) { if (q.__vc === a) { hit = 'a'; break; } if (q.__vc === b) { hit = 'b'; break; } }
  res.push(hit); } return res;
"""

INK_JS = r"""
// ink of each of two chart texts ALONE inside their common rectangle: hide the other one in zrender, redraw, count dark pixels
const [l, t, r, b, chartNo, ia, ib] = arguments[0];
const dom = document.querySelectorAll('[_echarts_instance_]')[chartNo]; if (!dom) return null;
const inst = echarts.getInstanceByDom(dom), zr = inst.getZr(), L = zr.storage.getDisplayList(true), A = L[ia], B = L[ib];
const c = dom.querySelector('canvas'); if (!A || !B || !c) return null;
const q = c.getBoundingClientRect(), sx = c.width / q.width, sy = c.height / q.height;
const x0 = Math.floor((l - q.left) * sx), y0 = Math.floor((t - q.top) * sy), w = Math.max(1, Math.ceil((r - l) * sx)), h = Math.max(1, Math.ceil((b - t) * sy));
const ink = () => { zr.refreshImmediately(); const d = c.getContext('2d').getImageData(x0, y0, w, h).data; let n = 0;
  for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 100 && (d[i] + d[i + 1] + d[i + 2]) < 450) n++; return n / (w * h); };
const others = L.filter(e => e !== A && e !== B), keep = others.map(e => e.ignore);
others.forEach(e => e.ignore = true);
B.ignore = true; const inkA = ink(); B.ignore = false; A.ignore = true; const inkB = ink(); A.ignore = false;
others.forEach((e, k) => e.ignore = keep[k]); zr.refreshImmediately();
return [inkA, inkB];
"""

SCENE_JS = r"""
const mods = ['SWCELL', 'THCELL'].map(k => window[k]).filter(m => m && m.build3D && m.state && m.state.cell);
if (!mods.length || !window.THREE) return null;
const M = mods[0], g = M.build3D(M.state.cell), out = [];
g.scene.updateMatrixWorld(true);
for (const o of g.objs) { if (!o.geometry || !o.geometry.attributes || !o.geometry.attributes.position) continue;
  let a = o.geometry.attributes.position.array, m = o.matrixWorld.elements; let bad = 0;
  const lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30];
  if (o.isInstancedMesh) {                       // vertices of every instance (instance matrix, then world matrix), capped
    const im = new THREE.Matrix4(), wm = new THREE.Matrix4(), v = new THREE.Vector3(), P = [];
    const n = Math.min(o.count, Math.max(1, Math.floor(300000 / Math.max(1, a.length / 3))));
    for (let k = 0; k < n; k++) { o.getMatrixAt(k, im); wm.multiplyMatrices(o.matrixWorld, im);
      for (let i = 0; i < a.length; i += 3) { v.set(a[i], a[i + 1], a[i + 2]).applyMatrix4(wm); P.push(v.x, v.y, v.z); } }
    a = P; m = new THREE.Matrix4().elements; }
  for (let i = 0; i < a.length; i += 3) { const x = a[i], y = a[i + 1], z = a[i + 2];
    const X = m[0] * x + m[4] * y + m[8] * z + m[12], Y = m[1] * x + m[5] * y + m[9] * z + m[13], Z = m[2] * x + m[6] * y + m[10] * z + m[14];
    if (!isFinite(X) || !isFinite(Y) || !isFinite(Z)) { bad++; continue; }
    lo[0] = Math.min(lo[0], X); lo[1] = Math.min(lo[1], Y); lo[2] = Math.min(lo[2], Z); hi[0] = Math.max(hi[0], X); hi[1] = Math.max(hi[1], Y); hi[2] = Math.max(hi[2], Z); }
  out.push({key: String((o.userData || {}).key || o.name || ''), kind: String((o.userData || {}).kind || ''), bad, n: a.length / 3, box: lo.concat(hi)}); }
return {objs: out, board: g.board || null};
"""

STACK_KINDS = {"cu", "fr4", "diel", "mask", "prepreg", "board", "sub"}
INNER_KINDS = {"via"}


def _inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _browser():
    from power_electronics_mcp.modules.delivery.viz.headless import Browser

    b = Browser()
    try:
        W, H = R.ATLAS["window"]
        b.m.set_window_rect(width=W, height=H)
    except Exception:
        pass
    return b


def _check_loaded(b, rep, where):
    A = R.ATLAS
    d = b.js(COLLECT_JS, A["colorbar_sel"])
    if d.get("err"):
        rep.add("ATLAS-JS-ERROR", d["err"], where)
    # overlaps (candidates by rectangles, confirmed by elementFromPoint at the intersection centre)
    T = d["texts"]
    cand = []
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if T[i]["id"] == T[j]["id"]:
                continue
            for ra in T[i]["rects"]:
                for rb in T[j]["rects"]:
                    ia = _inter(ra, rb)
                    w_ = min(ra[2], rb[2]) - max(ra[0], rb[0])
                    h_ = min(ra[3], rb[3]) - max(ra[1], rb[1])
                    share = min(
                        w_ / max(1e-9, min(ra[2] - ra[0], rb[2] - rb[0])),
                        h_ / max(1e-9, min(ra[3] - ra[1], rb[3] - rb[1])),
                    )
                    if ia > A["overlap_px2"] and share >= A["overlap_share"]:
                        cx = (max(ra[0], rb[0]) + min(ra[2], rb[2])) / 2
                        cy = (max(ra[1], rb[1]) + min(ra[3], rb[3])) / 2
                        cand.append((i, j, ia, cx, cy))
                        break
                else:
                    continue
                break
    if cand:
        dom = [
            (cx, cy, T[i]["id"], T[j]["id"])
            for i, j, ia, cx, cy in cand
            if not (T[i].get("canvas") or T[j].get("canvas"))
        ]
        tops = b.js(TOP_JS, [list(x) for x in dom]) if dom else []
        k = 0
        for i, j, ia, cx, cy in cand:
            a, c = T[i], T[j]
            if a.get("canvas") or c.get("canvas"):
                if a.get("canvas") and c.get("canvas") and a["path"] == c["path"]:
                    ra, rb = a["rects"][0], c["rects"][0]
                    box = [
                        max(ra[0], rb[0]),
                        max(ra[1], rb[1]),
                        min(ra[2], rb[2]),
                        min(ra[3], rb[3]),
                    ]
                    ink = b.js(INK_JS, box + [a["chartNo"], a["order"], c["order"]])
                    if ink is None or min(ink) >= A["canvas_ink"]:
                        rep.add(
                            "ATLAS-OVERLAP",
                            f"chart texts '{a['t'][:30]}' × '{c['t'][:30]}' overlap {ia:.0f} px²"
                            + (
                                f", each paints {min(ink) * 100:.0f} %+ of the common area"
                                if ink is not None
                                else ""
                            ),
                            f"{where} {a['path']}",
                        )
                continue
            top = tops[k]
            k += 1
            if top in ("a", "b"):
                lo = c if top == "a" else a
                rep.add(
                    "ATLAS-OVERLAP",
                    f"'{a['t'][:30]}' × '{c['t'][:30]}' overlap {ia:.0f} px² — '{lo['t'][:30]}' is covered",
                    f"{where} {a['path']} / {c['path']}",
                )
    for t in [
        t for t in T if t.get("canvas")
    ]:  # chart text and a filled component shape overlap (e.g. visualMap bar on axis labels)
        for f in d.get("fills") or []:
            if f["path"] == t["chart"]:
                ia = _inter(t["rects"][0], f["r"])
                if ia > A["overlap_px2"]:
                    on_top = "covered by" if f["order"] > t["order"] else "drawn over"
                    rep.findings.append(
                        Finding(
                            "ATLAS-OVERLAP",
                            f"chart text '{t['t'][:30]}' {on_top} a filled {f['type']} ({ia:.0f} px²) — "
                            f"intended only for value labels on bars",
                            f"{where} {t['chart']}",
                            level="warn",
                        )
                    )
                    break
    seen = set()
    for c in d["clipped"]:
        if c["over"] > A["clip_px"] and (c["id"], c["by"]) not in seen:
            seen.add((c["id"], c["by"]))
            rep.add(
                "ATLAS-CLIPPED",
                f"'{c['t']}' cut off by {c['by']} ({c['over']:.0f} px)",
                f"{where} {c['path']}",
            )
    for t in d["trunc"]:
        rep.add(
            "ATLAS-TRUNCATED",
            f"'{t['t']}' needs {t['need']} px, has {t['have']} px",
            f"{where} {t['path']}",
        )
    for cb in d["cbars"]:
        if cb["n"] < 2:
            rep.add(
                "ATLAS-COLORBAR",
                f"colour bar shows {cb['n']} tick value(s) {cb['nums']}",
                f"{where} {cb['path']}",
            )
    groups = {}
    for g in d["groups"]:
        groups.setdefault(g["g"], []).append(g["t"])
    for g, ts in groups.items():
        nums = [t for t in ts if re.match(r"^[−\-+]?\d+[.,]\d+$", t)]
        if (
            len(ts) >= 3
            and len(nums) == len(ts)
            and all(re.match(r"^[−\-+]?\d+[.,]0+$", t) for t in ts)
        ):
            rep.add(
                "ATLAS-NUMFMT", f"{ts[:5]} … all end in a zero decimal", f"{where} {g}"
            )
    for c in d["canv"]:
        if (
            c["painted"] > 200
            and c.get("cover", 1) >= A["uniform_cover"]
            and c["top"] >= A["uniform_frac"]
        ):
            rep.add(
                "ATLAS-UNIFORM",
                f"canvas {c['w']}×{c['h']}: {c['top'] * 100:.1f} % of the painted pixels share one colour",
                f"{where} {c['path']}",
            )
    sc = None
    try:
        sc = b.js(SCENE_JS)
    except Exception as e:
        rep.add("ATLAS-JS-ERROR", f"build3D failed: {str(e)[:200]}", where)
    if sc:
        objs = sc["objs"]
        for o in objs:
            if o["bad"]:
                rep.add(
                    "ATLAS-SCENE-NAN",
                    f"{o['kind']} '{o['key']}': {o['bad']} of {o['n']} vertices non-finite",
                    where,
                )
        stack = [o["box"] for o in objs if o["kind"] in STACK_KINDS and not o["bad"]]
        if stack:
            z0, z1 = min(b_[2] for b_ in stack), max(b_[5] for b_ in stack)
            tol = R.ATLAS["stack_tol"]
            bad = [
                o
                for o in objs
                if o["kind"] in INNER_KINDS
                and (o["box"][2] < z0 - tol or o["box"][5] > z1 + tol)
            ]
            if bad:
                o = bad[0]
                rep.add(
                    "ATLAS-SCENE-STACK",
                    f"{len(bad)} {o['kind']} object(s) leave the layer stack z {z0:.4g}…{z1:.4g}, e.g. '{o['key']}' "
                    f"z {o['box'][2]:.4g}…{o['box'][5]:.4g}",
                    where,
                )
        good = [o for o in objs if not o["bad"]]
        if good:  # the model must be centred at the origin in x/y
            import numpy as np

            B = np.array([o["box"] for o in good], float)
            lo, hi = B[:, :2].min(0), B[:, 3:5].max(0)
            c, ext = (lo + hi) / 2, max(hi - lo) or 1.0
            if np.abs(c).max() > R.ATLAS["center_frac"] * ext:
                rep.add(
                    "ATLAS-SCENE-OFFCENTER",
                    f"x/y centre at ({c[0]:.4g}, {c[1]:.4g}), extent {ext:.4g} — shift the geometry by "
                    f"({-c[0]:.4g}, {-c[1]:.4g}) at the export so pie/quadrant cuts go through the middle",
                    where,
                )
        if len(good) > 2:
            import numpy as np

            B = np.array([o["box"] for o in good], float)
            size = (B[:, 3:].max(0) - B[:, :3].min(0)).max() or 1.0
            for k_, o in enumerate(good):
                rest = np.delete(B, k_, 0)
                lo, hi = rest[:, :3].min(0), rest[:, 3:].max(0)
                out = max((lo - B[k_, :3]).max(), (B[k_, 3:] - hi).max())
                if out > R.ATLAS["outlier_frac"] * size:
                    rep.add(
                        "ATLAS-SCENE-OUTLIER",
                        f"{o['kind']} '{o['key']}' extends {out:.4g} beyond all other objects (scene size {size:.4g})",
                        where,
                    )
        rep.stats.setdefault("scene_objects", 0)
        rep.stats["scene_objects"] += len(objs)
    rep.stats.setdefault("texts", 0)
    rep.stats["texts"] += len(T)
    return rep


def _url(page, route=""):
    p = str(page)
    if p.startswith(("file:", "http:", "https:")):
        return p + (route or "")
    return Path(p).resolve().as_uri() + (route or "")


def check_page(page, route="", ready_js=None, name=None, b=None):
    """Check one page (file path or URL) at an optional '#kind/id' route."""
    rep = Report("atlas", name or f"{page}{route}")
    own = b is None
    t0 = time.perf_counter()
    try:
        b = b or _browser()
    except Exception as e:
        rep.add("ATLAS-UNCHECKED", f"no headless browser: {str(e)[:120]}")
        return rep
    try:
        rj = ready_js or "document.readyState === 'complete'"
        b.goto(_url(page, route), rj, timeout=R.ATLAS["timeout_s"])
        time.sleep(0.8)  # let layout settle (fonts, KaTeX, ECharts animation off)
        _check_loaded(b, rep, route or "page")
    except TimeoutError as e:
        rep.add("ATLAS-UNCHECKED", f"timeout: {str(e)[:160]}")
    finally:
        if own:
            b.close()
    rep.stats["seconds"] = round(time.perf_counter() - t0, 1)
    return rep


def _catalog(view_dir):
    p = Path(view_dir) / "app/data/catalog.js"
    if not p.exists():
        return []
    t = p.read_text()
    return json.loads(t.split("=", 1)[1].strip().rstrip(";")).get("entries", [])


READY = {
    "magnetics": "window.MAG && document.getElementById('loading') && (getComputedStyle(document.getElementById('loading')).display === 'none' "
    "|| /^WebGL/.test(document.getElementById('loading').textContent.trim()))",
    "sweep": "window.SWEEP && SWEEP.state && SWEEP.state.timing",
    "switchcell": "window.SWCELL && SWCELL.state && SWCELL.state.cell",
    "thermal": "window.THCELL && THCELL.state && THCELL.state.cell",
}


def check_atlas(view_dir, index="index.html", routes=None, name=None):
    """Landing page + every catalog entry of a published LE-Atlas folder (one browser session)."""
    view_dir = Path(view_dir)
    page = view_dir / index
    rep = Report("atlas", name or str(page))
    routes = (
        routes
        if routes is not None
        else [""]
        + [f"#{e.get('kind', 'magnetics')}/{e['id']}" for e in _catalog(view_dir)]
    )
    t0 = time.perf_counter()
    try:
        b = _browser()
    except Exception as e:
        rep.add("ATLAS-UNCHECKED", f"no headless browser: {str(e)[:120]}")
        return rep
    try:
        for r in routes:
            kind = r[1:].split("/")[0] if r else ""
            generic = (
                "document.readyState === 'complete' && ((window.SWCELL && SWCELL.state && SWCELL.state.cell) || "
                "(window.THCELL && THCELL.state && THCELL.state.cell) || !document.getElementById('loading') || "
                "!document.getElementById('loading').checkVisibility() || "
                "/^WebGL/.test(document.getElementById('loading').textContent.trim()))"
            )
            ready = (
                READY.get(kind, generic)
                if kind
                else "document.readyState === 'complete' && document.body.innerText.length > 0"
            )
            sub = Report("atlas", r)
            try:
                b.goto(
                    _url(page, r),
                    f"({ready}) || (document.getElementById('loading') && /^(Error|File)/.test(document.getElementById('loading').textContent.trim()))",
                    timeout=R.ATLAS["timeout_s"],
                )
                time.sleep(0.8)
                _check_loaded(b, sub, r or "landing")
            except TimeoutError as e:
                sub.add("ATLAS-UNCHECKED", f"timeout: {str(e)[:160]}", r)
            except Exception as e:  # page script/driver error while waiting
                sub.add("ATLAS-UNCHECKED", f"{type(e).__name__}: {str(e)[:160]}", r)
            rep.findings += sub.findings
            for k, v in sub.stats.items():
                if isinstance(v, (int, float)):
                    rep.stats[k] = rep.stats.get(k, 0) + v
    finally:
        b.close()
    rep.stats["pages"] = len(routes)
    rep.stats["seconds"] = round(time.perf_counter() - t0, 1)
    return rep


def check_publish(view_dir, allow=()):
    """For power_electronics_mcp.modules.delivery.viz.viewer_data.publish(): check, stamp view/index.html, raise on errors (error mode)."""
    rep = check_atlas(view_dir)
    rep.apply_allow(allow)
    write_stamp(Path(view_dir) / "index.html", rep)
    return finish(rep, allow)


def add_cli(sub):
    p = sub.add_parser(
        "atlas", help="check a LE-Atlas folder (landing + all entries) or one HTML page"
    )
    p.add_argument("target")
    p.add_argument("--route", action="append")
    p.add_argument("--allow", default="")

    def run(a):
        t = Path(a.target)
        rep = (
            check_atlas(t, routes=a.route)
            if t.is_dir()
            else check_page(t, route=(a.route or [""])[0])
        )
        rep.apply_allow([x for x in a.allow.split(",") if x])
        print(rep.text())
        return 1 if rep.errors else 0

    p.set_defaults(func=run)
