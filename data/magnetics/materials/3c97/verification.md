# Verification coreloss · steinmetz_3c97

**Date:** 2026-11-16 23:52  
**Result:** NOT PASSED

## Reference
Ferroxcube datasheet 3C97: digitised Pv(B̂, f, T) points under sinusoidal excitation (data.yaml).

## Tolerance (set before the run)
±15 % per point (Spec §5) for the fit and leave-one-frequency-out prediction; iGSE(sine)/Steinmetz ±1 %

## Setup
Band-wise Steinmetz model (power_electronics_mcp.modules.magnetics.coreloss.BandSteinmetz): at each support frequency [100. 200. 400.] kHz Pv = k_j B̂^β_j, β = [2.52 2.51 2.35], common temperature term exp(Σ a_i u^i), u=(T−100)/50; log-log interpolation between the support points. 31 points, B̂ 25–250 mT, T 50–120 °C (design range; core limit 100 °C). **Validity range = this data range.** iGSE: triangular flux from square-wave voltage, closed form against numerical iGSE integration.

## Result

| Quantity | Value | Reference | Unit | Rel. dev. | Tolerance | ok |
|---|---|---|---|---|---|---|
| max |error| fit (as 1+x) | 1.04794 | 1 | – | +4.794 % | ±15 % | ✔ |
| max |error| leave-one-f-out (as 1+x) | 1.19695 | 1 | – | +19.695 % | ±15 % | ✘ |
| iGSE triangle/sine: closed form vs. numerical | 0.870404 | 0.869995 | – | +0.047 % | ±1 % | ✔ |

## Plot
![coreloss_steinmetz_3c97](img/coreloss.png)

## Notes
RMS error of the fit 2.3 %. Leave-one-frequency-out (support point 200 kHz interpolated from 100 and 400 kHz) = uncertainty of the interpolation between the support frequencies. If deviation > 15 %: use a +20 % core-loss reserve in the sweeps. 3C95: the datasheet's Pv(B) and Pv(T) curves contradict each other at 100 °C (see extraction_notes).
