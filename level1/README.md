# Level-1 simulator: feature-level oracle attacker

Everything here is computational (no field data). Reproduce: `python xlayer_sim.py . && python make_figures.py .` (about 45 s).

## What is simulated
- **CSI layer:** 915 MHz, 16 MHz band (802.11ah-like), 16 subcarriers; LOS (K = 3 dB) + 8 scatterers, each with a static part (metal clutter) and a dynamic part (κ_dyn = 15 % of scatter power); four devices at 19–28 dB SNR. Sync-offset-invariant features, per-device Gaussian fingerprint, Mahalanobis score.
- **Process layer:** pump → pipeline → tank plant with pump/valve/demand transients. Leave-one-out residuals from a twin with 3 % parameter mismatch (pressure-drop law, mass balance).
- **Calibration/fusion:** split-conformal p-values per layer; Fisher and min-p fusion; thresholds set at 1 % per-packet FPR on a held-out benign set.
- **Attackers (all impersonate one device):** naive, replay, stealth forgery (bias b·σ below the process gate), adaptive (learned CSI model + stealth bias), proximity (Bessel spatial correlation), insider (authentic CSI).

## Headline results (per-packet detection rate at 1 % FPR; mean ± sd, 10 seeds)
| Attack | CSI only | Process only | Fused (Fisher) | Fused (min-p) |
|---|---|---|---|---|
| A1 naive spoof | 0.85 ± 0.13 | 0.73 ± 0.01 | 0.95 ± 0.04 | 0.93 ± 0.05 |
| A2 replay | 0.86 ± 0.11 | 0.58 ± 0.06 | 0.88 ± 0.09 | 0.88 ± 0.10 |
| A3 stealth forgery (b = 1.5σ) | 0.88 ± 0.12 | 0.12 ± 0.02 | 0.84 ± 0.12 | 0.81 ± 0.18 |
| A4 adaptive: learned CSI (n_obs = 300, σ_pe = 0.25) + stealth | 0.00 ± 0.00 | 0.12 ± 0.02 | 0.10 ± 0.02 | 0.07 ± 0.01 |
| A5 insider (authentic CSI) | 0.01 ± 0.00 | 0.12 ± 0.02 | 0.08 ± 0.01 | 0.08 ± 0.01 |

Benign false-alarm rates: 1.2 % / 1.1 % / 1.1 % / 1.0 % (target 1 %).

## Findings
1. Against an attacker who forges only the process layer, the CSI layer lifts stealth-forgery detection from about 12 % to about 80–90 %.
2. Against an attacker with an accurate CSI replica (pre-equalisation error σ_pe ≤ 0.5 of the natural per-feature spread), the CSI layer is blind (detection ≈ 0–3 %) and fusion adds no power. The largest undetected bias then is b* ≈ 1.6σ for fusion versus 1.35σ for process only, so fusion costs about 0.25σ of extra stealth budget. The size of the attacker's CSI log hardly matters (n_obs = 10 to 1000, Fig. 2a).
3. Once σ_pe reaches about 1.0, the CSI layer detects 10–48 % even with no process bias, so b* drops to about 0 (Fig. 2b). The contribution is therefore a quantified requirement: to stay hidden, the attacker must replicate the victim's CSI to within roughly half the natural variability.
4. A two-sided CSI test (also flagging unusually low scores) does not recover detection of the learned attacker (checked ad hoc; not in `xlayer_sim.py`).
5. Proximity: an attacker within about 3 cm (≈ λ/10) of the victim evades CSI (Fig. 3).
6. Static-calibrated conformal thresholds inflate CSI false alarms from 1.2 % to 4.4 % at drift δ = 0.5 (Fig. 4a).
7. The headline result depends strongly on how static the RF environment is: stealth-forgery detection by CSI falls from 1.00 (κ_dyn = 0.05) to 0.21 (κ_dyn = 0.5) (Fig. 4b).

## Limitations
- Synthetic channel and plant; the attacker's CSI model is Gaussian and matched to the detector's feature set (a deliberately strong attacker).
- Attacker links share the victim's power-delay profile (conservative for the defender).
- Per-packet decisions at 1 % FPR would produce frequent false alarms at 1 packet/s; windowed or sequential detection is needed for a realistic operating point.
- E4 shows only benign FPR drift, because the attacker's own scores do not depend on the victim's drift.
