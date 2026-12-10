Design check for a 3 kW DAB (400/400 V, n=1, L_sigma 30 uH, 100 kHz, IMT65R020M2H):

(a) The phase shift (rad) needed for a target power of 3000 W.
(b) N97 core loss at 100 kHz, 0.1 T, 100 C — for sine, and for the DAB trapezoid flux with d0=0.5. Report P_v in W/m3 for both and which is worse.
(c) Litz winding loss for 800 strands of 0.1 mm diameter in a 2 mm bundle, 2 m winding length, at 150 kHz, with h2_int=1e-4 (field integral). Report R_dc_per_m, R_prox_ohm, R_ac_ohm.
(d) Fit the Rac ladder for that winding's R_ac(f) (f from 1 kHz to 6 MHz, R(f) = 1e-3 * (1 + 10.6*(f/150e3)^2), L_target 30 uH), then simulate the 400/400 V point at 2000 W in ngspice WITH the Rac ladder. Report P_out and P_wdg.
(e) Thermal Zth: fit Z(t) = 1 - exp(-t/10) over t in [1e-3, 100] s. Report max_fit_rel_err and the Cauer capacitances.

Use the pe-design-mcp tools for every value. Never invent numbers. Report each answer with units. If a tool fails, say so.
