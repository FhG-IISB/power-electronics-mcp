# More Tools (Design & Winding Batch) Implementation Plan

**Goal:** Add 4 thin, KB-verified typed MCP tools to `pe-design-mcp` — `dab_phi_solve`, `litz_winding_loss`, `rac_ladder` (+ `ngspice_dab_sps` Rac upgrade), `thermal_zth` — keeping the exact safety model (fixed lepy entry points, data params only, no shell / no file writes).

**Architecture:** Each new tool follows the existing pattern in `server.py`: a `Tools` method wrapping one verified lepy entry point (all input validation and known caveats encoded in the MCP-facing docstring), plus a `@tool` wrapper in `build_server` that catches `RunnerError` into `{"ok": False, "error": ...}`. The ngspice upgrade replaces the placeholder ideal-secondary `Ladder` with a fitted Rac ladder when the caller supplies winding R(f) points. No new subsystems, no new server files.

**Tech stack:** Python 3.12, `mcp`, `lepy` (editable, relative path), `numpy`; `scipy` comes with lepy (needed by `foster_fit`/`fit_ladder`). Tests with `pytest`; lint/format gate: `ruff check` + `ruff format --check` (dev deps).

**Spec:** approved scope — "Design & winding batch": `dab_phi_solve`, `litz_winding_loss`, `rac_ladder` + ngspice upgrade, `thermal_zth`. Card sources: `mag.n97-vs-3c97` / `mag.coreloss-interpolation` (DAB analytic), `mag.litz-albach`, `mag.rac-ladder`, `thermal.cell-models` (V6.2 zth).

## Global constraints

- Safety model: every tool is a fixed lepy entry point with validated data parameters only; no script path, no command string, no freeform code; server returns structured results inline. Solver subprocess (ngspice) stays behind the guarded runner.
- lepy must be imported only inside tool methods (as today) so `--kb`/`LEPY_KB` resolution stays at call time; keep `Tools(kb)` stateless beyond the PATH fix in `__post_init__`.
- No code comments; docstrings only where a tool needs them (the MCP tool descriptions are the deliverable and carry the card lessons).
- `ruff check` + `ruff format --check` must pass before each commit; focused pytest runs, CPU only (no GPU code here).
- Existing 15 tests must stay green; every new tool gets at least one known-answer test anchored to the card/archive values quoted in its task.
- Naming: MCP tool names are the public interface — `dab_phi_solve`, `litz_winding_loss`, `rac_ladder`, `thermal_zth`; output keys are explicit and units are in the key names (e.g. `phi_rad`, `R_dc_per_m`).

## Review focus

- **dab_phi_solve unreachable power:** requested P above the converter's maximum (P(φ) is unimodal) must return the honest error path, not NaN/Inf. Pin with a test asserting `RunnerError` for P ≫ P_max. (Task 1)
- **litz d_s/δ corners:** validity is d_s ≲ 2δ (card: −6 % at d_s/δ = 2.3). `lam` must stay in [0,1] — reject outside. `h2_int=None` must return `R_prox_per_m: None` (honest absence), never a fabricated 0. (Task 2)
- **rac_ladder round-trip:** fitting a known R(f) must reproduce it within the card's ≤ 1.1 % up to 6 MHz; a degenerate input (all-zero R, L_target ≤ 0) must raise, not hang the NNLS. (Task 3)
- **ngspice upgrade backward compatibility:** default call (no Rac points) must behave exactly as today (P_out ≈ P_set ± 3 %); only the optional ladder path changes the model. (Task 4)
- **thermal_zth degeneracies:** n_max < 1 or non-monotonic t must raise; a single-RC curve must fit to ≤ 2 % (card V6.2) and Cauer chaining must reproduce Z. (Task 5)
- **Combination matrix:** litz dims (d_strand × f × lam × h2_int present/absent), zth dims (n_max × curve shape), each corner pinned by its owning task below.

---

### Task 1: `dab_phi_solve` — inverse DAB design (given P → φ)

**Files:**
- Modify: `src/pe_design_mcp/server.py` — `Tools.dab_phi_solve` method + `@tool dab_phi_solve` in `build_server`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `lepy.dab.analytic.solve_phi(V1, V2, n, L, f, alpha1, alpha2, P, sign=+1) -> float | None`; `lepy.dab.analytic.p_sps(V1, V2, n, L, f, phi) -> float`
- Produces: `dab_phi_solve(v1_v, v2_v, n, l_uh, f_hz, p_target_w, a1_deg=0.0, a2_deg=0.0) -> {"ok": true, "phi_rad", "phi_deg", "p_analytic_w", "reachable"}` or `{"ok": false, "error"}`

- [ ] **Step 1: Write the failing test**

```python
def test_dab_phi_solve_roundtrip():
    r = T.dab_phi_solve(400.0, 400.0, 1.0, 30.0, 100e3, 2963.0)
    assert r["ok"] is True
    assert r["phi_rad"] == pytest.approx(0.4, rel=0.01)      # p_sps(0.4) = 2963.0 exactly
    assert r["p_analytic_w"] == pytest.approx(2963.0, rel=0.01)

def test_dab_phi_solve_unreachable():
    with pytest.raises(RunnerError):                          # P(φ) max ≪ 50 kW
        T.dab_phi_solve(400.0, 400.0, 1.0, 30.0, 100e3, 50000.0)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_tools.py -k dab_phi_solve -v`
Expected: FAIL — `AttributeError: 'Tools' object has no attribute 'dab_phi_solve'`

- [ ] **Step 3: Implement `Tools.dab_phi_solve` and the `@tool` wrapper**

In the method: `from lepy.dab.analytic import solve_phi, p_sps`; `alpha = np.deg2rad([a1_deg, a2_deg])`; `phi = solve_phi(v1_v, v2_v, n, l_uh*1e-6, f_hz, alpha[0], alpha[1], p_target_w)`; `if phi is None: raise RunnerError("power not reachable (above converter maximum)")`; return `phi_rad`, `phi_deg=float(np.rad2deg(phi))`, `p_analytic_w=float(p_sps(...))`. Docstring (MCP-facing) states: analytic SPS closed form, ±3 % vs cycle_vec (dead time / R), use `dab_operating_point` when losses/ZVS matter, and that unreachable power raises.

- [ ] **Step 4: Run it to verify it passes**

Run: `pytest tests/test_tools.py -k dab_phi_solve -v`
Expected: PASS (both tests)

- [ ] **Step 5: Commit** (ruff gate + focused tests; `commit` skill style)

---

### Task 2: `litz_winding_loss` — strand-level litz R_ac

**Files:**
- Modify: `src/pe_design_mcp/server.py` — `Tools.litz_winding_loss` + `@tool litz_winding_loss`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `lepy.magnetics.litz.Litz(n, d_s, d_b, sigma=SIGMA_CU_100C)` with methods `r_dc_per_m()`, `r_skin_ideal_per_m(f)`, `r_skin_solid_eq_per_m(f)`, `r_skin_real_per_m(f, lam)`, `r_prox(f, h2_int)`; constants `SIGMA_CU_100C = 1/(1.72e-8*(1+0.00393*80))`
- Produces: `litz_winding_loss(n_strands, d_strand_um, d_bundle_mm, f_hz, h2_int=None, lam=0.8) -> {"R_dc_per_m", "R_skin_real_per_m", "R_prox_per_m"|None, "R_ac_per_m", "R_ac_over_R_dc", "d_s_over_delta"}`

- [ ] **Step 1: Write the failing test**

```python
def test_litz_winding_loss_known_answer():
    r = T.litz_winding_loss(800, 100.0, 2.0, 150e3)            # 800x0.1 mm, bundle 2 mm (card: pot core P66/56)
    sigma = 1 / (1.72e-8 * (1 + 0.00393 * 80))
    a_cu = 800 * np.pi * (100e-6 / 2) ** 2
    assert r["R_dc_per_m"] == pytest.approx(1 / (sigma * a_cu), rel=0.01)
    assert r["R_ac_over_R_dc"] > 1.0                            # skin raises R
    assert r["R_prox_per_m"] is None                            # no h2_int -> honest None
    assert 0.0 < r["d_s_over_delta"] < 3.0

def test_litz_winding_loss_with_h2_and_lam_bounds():
    r = T.litz_winding_loss(800, 100.0, 2.0, 150e3, h2_int=1e-4)
    assert r["R_prox_per_m"] is not None and r["R_prox_per_m"] > 0
    with pytest.raises(RunnerError):                            # lam outside [0,1]
        T.litz_winding_loss(800, 100.0, 2.0, 150e3, lam=1.5)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_tools.py -k litz -v`
Expected: FAIL — no attribute `litz_winding_loss`

- [ ] **Step 3: Implement `Tools.litz_winding_loss` and the `@tool` wrapper**

In the method: `from lepy.magnetics.litz import Litz, delta`; validate `0 <= lam <= 1` (else `RunnerError`) and `n_strands > 0, d_strand_um > 0, d_bundle_mm >= d_strand_um/1000`; build `Litz(n_strands, d_strand_um*1e-6, d_bundle_mm*1e-3)`; `r_dc = lz.r_dc_per_m()`; `r_skin = lz.r_skin_real_per_m(f_hz, lam)`; `r_prox = None if h2_int is None else float(lz.r_prox(f_hz, h2_int))`; `r_ac = r_skin + (r_prox or 0.0)`; `d_s_over_delta = (d_strand_um*1e-6) / delta(f_hz)`. Docstring: card `mag.litz-albach` — skin vs proximity split, h2_int = ∫|Ĥ/Î|²dV from a 1 A homogenised magnetostatic FEM (proximity dominates ≈98 % at 150 kHz for 0.1 mm), valid d_s ≲ 2δ, λ_s typical 0.7–0.9.

- [ ] **Step 4: Run it to verify it passes**

Run: `pytest tests/test_tools.py -k litz -v`
Expected: PASS (both tests)

- [ ] **Step 5: Commit**

---

### Task 3: `rac_ladder` — Foster RL ladder fit of R_ac(f)

**Files:**
- Modify: `src/pe_design_mcp/server.py` — `Tools.rac_ladder` + `@tool rac_ladder`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `lepy.magnetics.rac_ladder.fit_ladder(f, R, R0, L_target, n_sec=8, f_lo=None, f_hi=None, rel=True)`; `Ladder(R0, Rk, tau, L_main)` with `Z(f)`, `R(f)`
- Produces: `rac_ladder(f_hz: list[float], r_ohm: list[float], l_target_h: float, n_sec: int = 8) -> {"R0", "Rk", "tau", "L_main", "fit_max_rel_err"}`

- [ ] **Step 1: Write the failing test**

```python
def test_rac_ladder_roundtrip():
    f = np.logspace(3, 6, 21)                                    # 1 kHz .. 1 MHz (card: fit <= 1.1 % up to 6 MHz)
    r0 = 1e-3
    r_ref = r0 * (1 + 10.6 * (f / 150e3) ** 2)                   # card litz: R_ac/R_DC = 11.6 at 150 kHz (proximity ~ f^2)
    out = T.rac_ladder(list(f), list(r_ref), 10e-6)              # L_target 10 uH
    lad = Ladder(out["R0"], np.asarray(out["Rk"]), np.asarray(out["tau"]), out["L_main"])
    err = np.max(np.abs(lad.R(f) / r_ref - 1))
    assert err <= 0.011                                           # card: fit <= 1.1 %
    assert out["fit_max_rel_err"] <= 0.011

def test_rac_ladder_rejects_degenerate():
    with pytest.raises(RunnerError):                             # L_target <= 0
        T.rac_ladder([1e3, 1e4], [1e-3, 1e-3], 0.0)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_tools.py -k rac_ladder -v`
Expected: FAIL — no attribute `rac_ladder`

- [ ] **Step 3: Implement `Tools.rac_ladder` and the `@tool` wrapper**

In the method: `from lepy.magnetics.rac_ladder import fit_ladder`; validate `len(f_hz) == len(r_ohm) >= 2`, `l_target_h > 0`, all `r_ohm > 0` (else `RunnerError`); `R0 = min(r_ohm)` (DC limit); `lad = fit_ladder(np.asarray(f_hz), np.asarray(r_ohm), R0, l_target_h, n_sec=n_sec)`; compute fit error via `lad.R(f)` vs input; return `R0, Rk=list(lad.Rk), tau=list(lad.tau), L_main, fit_max_rel_err`. Docstring: card `mag.rac-ladder` — passive Foster ladder (NNLS, R_k ≥ 0), τ log-spaced 1 kHz–200 MHz, fit ≤ 1.1 %, feeds `ngspice_dab_sps` via the optional Rac points.

- [ ] **Step 4: Run it to verify it passes**

Run: `pytest tests/test_tools.py -k rac_ladder -v`
Expected: PASS (both tests)

- [ ] **Step 5: Commit**

---

### Task 4: `ngspice_dab_sps` Rac ladder upgrade (backward compatible)

**Files:**
- Modify: `src/pe_design_mcp/server.py` — `Tools.ngspice_dab_sps` signature + Case construction; `@tool ngspice_dab_sps` signature
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: Task 3's `fit_ladder`; `Ladder` (already imported); recipe `Case(f, L_sigma, L_m, ladP, ladS, ...)` from `dab_sps_power_control.py`
- Produces: new optional params `rac_f_hz: list[float] | None = None`, `rac_r_ohm: list[float] | None = None`; output unchanged plus `"winding_model": "ideal" | "rac-ladder"`

- [ ] **Step 1: Write the failing test**

```python
def test_ngspice_dab_sps_default_still_ideal():
    r = T.ngspice_dab_sps(400.0, 400.0, 2000.0, 100e3, 30.0)
    assert r.get("ok") == 1.0
    assert r["P_out"] == pytest.approx(2000, rel=0.03)          # backward compatible
    assert r["winding_model"] == "ideal"

def test_ngspice_dab_sps_with_rac_ladder():
    f = np.logspace(3, 6, 13)
    r_ref = 1e-3 * (1 + 10.6 * (f / 150e3) ** 2)                 # card litz: R_ac/R_DC = 11.6 at 150 kHz
    r = T.ngspice_dab_sps(400.0, 400.0, 2000.0, 100e3, 30.0, rac_f_hz=list(f), rac_r_ohm=list(r_ref))
    assert r.get("ok") == 1.0
    assert r["winding_model"] == "rac-ladder"
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_tools.py -k ngspice -v`
Expected: FAIL — `winding_model` key absent

- [ ] **Step 3: Implement the upgrade**

Validate that `rac_f_hz`/`rac_r_ohm` are both given or both `None` (else `RunnerError`). When given: fit the primary ladder with `fit_ladder(f, R, R0=min(R), L_target=l_sig, n_sec=8)` (reuse the same logic as Task 3 — import from lepy directly, do not call the tool), set `ladP = fitted`, `ladS = Ladder(R0=1e-3, Rk=[], tau=[], L_main=l_sig)` (secondary stays ideal — documented); `L_m` unchanged. When `None`: identical to today. Return `"winding_model"`. Update the MCP docstring: Rac ladder adds winding AC loss to the fast model; without it, winding loss is not modelled.

- [ ] **Step 4: Run it to verify it passes**

Run: `pytest tests/test_tools.py -k ngspice -v`
Expected: PASS (both tests; default case still ≈2000 W)

- [ ] **Step 5: Commit**

---

### Task 5: `thermal_zth` — Foster fit + Cauer conversion

**Files:**
- Modify: `src/pe_design_mcp/server.py` — `Tools.thermal_zth` + `@tool thermal_zth`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `lepy.thermal.zth.foster_fit(t, Z, n_max=6, per_decade=4, rel_weight=True, refine=True) -> (R, tau)`, `foster_to_cauer(R, tau) -> (Rc, Cc)`, `foster_z(t, R, tau)`
- Produces: `thermal_zth(t_s: list[float], z_kw: list[float], n_max: int = 6) -> {"R_KperW", "tau_s", "Rc_KperW", "Cc_JperK", "max_fit_rel_err"}`

- [ ] **Step 1: Write the failing test**

```python
def test_thermal_zth_single_rc():
    t = np.logspace(-3, 2, 60)
    z_ref = 1.0 * (1 - np.exp(-t / 10.0))                        # R=1 K/W, tau=10 s
    r = T.thermal_zth(list(t), list(z_ref))
    z_fit = np.sum(np.asarray(r["R_KperW"])[:, None] * (1 - np.exp(-t[None, :] / np.asarray(r["tau_s"])[:, None])), axis=0)
    assert np.max(np.abs(z_fit / z_ref - 1)) <= 0.02            # card V6.2: <= 2 %
    assert r["max_fit_rel_err"] <= 0.02
    assert len(r["Rc_KperW"]) >= 1 and all(c > 0 for c in r["Cc_JperK"])

def test_thermal_zth_rejects_degenerate():
    with pytest.raises(RunnerError):                            # n_max < 1
        T.thermal_zth([1e-3, 1e-2], [0.1, 0.5], n_max=0)
    with pytest.raises(RunnerError):                            # non-positive t
        T.thermal_zth([0.0, 1e-2], [0.1, 0.5])
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_tools.py -k thermal_zth -v`
Expected: FAIL — no attribute `thermal_zth`

- [ ] **Step 3: Implement `Tools.thermal_zth` and the `@tool` wrapper**

In the method: `from lepy.thermal.zth import foster_fit, foster_to_cauer, foster_z`; validate `n_max >= 1`, `len(t_s) == len(z_kw) >= 2`, all `t > 0`, all `z > 0` (else `RunnerError`); `R, tau = foster_fit(np.asarray(t_s), np.asarray(z_kw), n_max=n_max)`; `Rc, Cc = foster_to_cauer(R, tau)`; `err = max|foster_z(t,R,tau)/z - 1|`; return lists + `max_fit_rel_err`. Docstring: card `thermal.cell-models` V6.2 — Foster ≤ 6 terms ≤ 1 % fit, Cauer chainable for Z_jc + Z_ca (Foster only sums against an ideal sink); fit a Z(t) curve from a measurement, grid step response, or datasheet.

- [ ] **Step 4: Run it to verify it passes**

Run: `pytest tests/test_tools.py -k thermal_zth -v`
Expected: PASS (both tests)

- [ ] **Step 5: Commit**

---

### Task 6: README + full-suite verification

**Files:**
- Modify: `README.md` — tool table, verification paragraph, roadmap
- Test: full suite

**Interfaces:**
- Consumes: all tasks 1–5 deliverables
- Produces: README documenting the 4 new tools with their card sources

- [ ] **Step 1: Update the README tool table and status**

Add the 4 tools to the table (with the "Verified against" card each), note the `ngspice_dab_sps` winding-model options, update "v1: 6 tools" → "v2: 10 tools".

- [ ] **Step 2: Run the full suite**

Run: `pytest tests/test_tools.py -q`
Expected: 19 tests pass (15 existing + 4 new tools × their tests), ruff clean (`ruff check src tests`, `ruff format --check src tests`)

- [ ] **Step 3: Commit**

---

## Self-review

1. **Spec coverage:** all 4 approved tools have a task; the ngspice Rac upgrade is its own task (Task 4) with backward-compat pinned. README/verification is Task 6. ✓
2. **Step scan:** every step is one checkable action; test values are exact (p_sps(0.4)=2963.0, R_dc formula, ≤1.1 %/≤2 % tolerances from cards). No "TBD"/"handle edge cases" lines. ✓
3. **Type consistency:** `rac_ladder` tool output keys (`R0/Rk/tau/L_main`) match `Ladder` constructor args used in Task 4; `thermal_zth` keys match `foster_z` math in the test; `dab_phi_solve` consumes `solve_phi`/`p_sps` signatures verbatim. ✓
4. **Review focus:** each focus line has a pinning test — unreachable power (T1), lam bounds + h2_int=None (T2), degenerate L_target (T3), backward compat (T4), n_max/t>0 degeneracies + single-RC fit (T5). ✓
5. **Proportion:** plan ≈ interfaces + one test per behavior; bodies described in one line each where the signature/tests decide the rest. ✓

## Execution handoff

Plan saved to `docs/plans/2026-12-10-more-tools.md`. Recommend **inline execution**: the 4 tools are independent, share one file, and each ships its own test cycle — a fresh reviewer pass over the whole branch after Task 6 (code-review skill) is cheaper than per-task subagent review and the blast radius is small (one server file, no shared interfaces beyond the Ladder keys Task 3→4).
