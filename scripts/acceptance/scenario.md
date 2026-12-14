Design check for a 3 kW DAB (400/400 V, n=1, L_sigma 30 uH, 100 kHz, IMT65R020M2H):

(a) The phase shift (rad) needed for a target power of 3000 W.
(b) N97 core loss at 100 kHz, 0.1 T, 100 C — for sine, and for the DAB trapezoid flux with d0=0.5. Report P_v in W/m3 for both and which is worse.
(c) Litz winding loss for 800 strands of 0.1 mm diameter in a 2 mm bundle, 2 m winding length, at 150 kHz, with h2_int=1e-4 (field integral). Report R_dc_per_m, R_prox_ohm, R_ac_ohm.
(d) Fit the Rac ladder for that winding's R_ac(f) (f from 1 kHz to 6 MHz, R(f) = 1e-3 * (1 + 10.6*(f/150e3)^2), L_target 30 uH), then simulate the 400/400 V point at 2000 W in ngspice WITH the Rac ladder. Report P_out and P_wdg.
(e) Thermal Zth: fit Z(t) = 1 - exp(-t/10) over t in [1e-3, 100] s. Report max_fit_rel_err and the Cauer capacitances.
(f) Field step: PQ40/40 core (pq40_40_tdk), mu_r 1500, one 5-turn winding as r-z meridian disks around r 12-16 mm at z 6 mm (radius 0.2 mm, metres), a single case with 1 A-turn, axisym True. Report L = 2W/I^2.
(g) Design-space step: use dab_design_space with the SiC reference design (400/400 V, n=1, L 13.77 uH, 200 kHz, dev IMT65R020M2H, core n97) and a level-1 table at /user_data/coelho/tmp/pe-dm-l1.npz that you CREATE with the shell (np.savez: keys d, p_rel, fam, a1, a2, phi, ok; d = n*V2/V1, p_rel = P/(d*V1^2/(8*f*L)), families SPS+TPS, phi 0.3/0.4, ok True) and LEAVE in place - one operating point at 3000 W. Report the SPS phi and P_loss.
(h) Bias-aware core loss: build a synthetic measured dataset with magnetics_bias_loss from the law P_v = kH * 2e-3 * f^1.7 * B^2.6 (f in Hz, B in T AC peak) at DC biases H = 0/15/30/45 A/m with multipliers kH = 1.0/1.3/1.9/2.6, Duty_P = Duty_N = 0.5, Temperature = 90 C, frequencies 112/126/141/159/178/200 kHz, B from 0.015 to 0.1 T (8 points, log-spaced) - one row per (H, f, B) with columns Frequency, Flux_Density, DC_Bias, Duty_P, Duty_N, Temperature, Power_Loss. Query at 150 kHz, 0.04 T, bias 0 with kind tri0.5, t_c 90, f0_hz 150e3. Report P_v in W/m3 and the local alpha/beta.
(i) Partial inductances: with magnetics_partial_l compute (1) the Grover self-inductance of a 0.5 m straight bar of 2 x 0.5 mm cross-section and (2) the mutual inductance of two coaxial filaments 50 mm long at 1 mm spacing. Report both in nH.


Use the pe-design-mcp tools for every value. Never invent numbers. Report each answer with units. If a tool fails, say so.
