# Validation

How well new instances of the past runs reproduce the real runs. Each comparison simulates a run
many times with `NetworkGenerator` and places the real value among the simulated ones; a statistic
is flagged (`*`) when the real value falls outside the central 90% of the simulations. With 19
(LIGO-only runs) or 30 (runs with Virgo) statistics, a perfect model leaves about 2 or 3 outside by
chance.

## All runs with the condition presets

Sixty simulations per run with the run's condition preset, planned breaks and scheduled exits
(`conditions=run`, `planned_breaks=run`, `scheduled_exits=run`), 60 s steps; real / simulated
median [5%, 95%]. P(both DOWN)/indep. is the fraction of time both detectors are down, divided by
the product of their down fractions (1 for independent detectors).

| Statistic | O1 | O2 | O3a | O3b | O4a | O4b |
| --- | --- | --- | --- | --- | --- | --- |
| P(both DOWN)/indep. H1-L1 | 1.40 / 1.23 [1.13, 1.36] * | 1.59 / 1.47 [1.37, 1.60] | 1.67 / 1.53 [1.38, 1.69] | 2.03 / 1.71 [1.50, 1.98] * | 1.69 / 1.42 [1.28, 1.61] * | 1.33 / 1.21 [1.15, 1.31] * |
| P(both DOWN)/indep. H1-V1 |  |  | 0.95 / 1.10 [1.00, 1.23] * | 1.12 / 1.16 [0.98, 1.33] |  | 1.28 / 1.24 [1.12, 1.34] |
| P(both DOWN)/indep. L1-V1 |  |  | 1.07 / 1.17 [1.04, 1.29] | 1.19 / 1.20 [1.03, 1.35] |  | 1.52 / 1.26 [1.10, 1.43] * |
| Duty factor H1 | 0.60 / 0.62 [0.53, 0.68] | 0.59 / 0.59 [0.54, 0.63] | 0.71 / 0.71 [0.65, 0.75] | 0.79 / 0.75 [0.69, 0.79] | 0.68 / 0.67 [0.60, 0.71] | 0.48 / 0.50 [0.45, 0.53] |
| Duty factor L1 | 0.51 / 0.53 [0.46, 0.58] | 0.58 / 0.60 [0.56, 0.63] | 0.76 / 0.75 [0.71, 0.78] | 0.77 / 0.76 [0.72, 0.79] | 0.69 / 0.72 [0.67, 0.77] | 0.68 / 0.68 [0.64, 0.72] |
| Duty factor V1 |  |  | 0.76 / 0.76 [0.70, 0.79] | 0.76 / 0.75 [0.68, 0.78] |  | 0.71 / 0.73 [0.65, 0.77] |
| Weekly duty-factor rank correlation H1-L1 | 0.13 / 0.28 [-0.18, 0.68] | 0.52 / 0.56 [0.28, 0.74] | -0.03 / 0.21 [-0.11, 0.49] | -0.35 / 0.17 [-0.25, 0.49] * | 0.40 / 0.12 [-0.17, 0.42] | -0.04 / 0.15 [-0.05, 0.42] |
| Consecutive-lock correlation | 0.03 / 0.00 [-0.07, 0.09] | 0.16 / 0.10 [-0.00, 0.22] | 0.12 / 0.05 [-0.01, 0.12] * | 0.06 / 0.06 [0.00, 0.11] | 0.05 / 0.03 [-0.03, 0.10] | 0.12 / 0.04 [-0.01, 0.10] * |
| Statistics outside the 90% band | 1 of 19 | 3 of 19 | 4 of 30 | 3 of 30 | 2 of 19 | 6 of 30 |

The full set of statistics per run (weekly variability and autocorrelation, lock and relock
survival at several durations):

![LIGO runs](figures/6a_calibration_ligo.png)

![Runs with Virgo](figures/6b_calibration_hlv.png)

![Duty factors and network states](figures/7_validation.png)

## Without conditions

Fifty simulations per run on the templates alone (no condition preset; planned breaks, scheduled
exits and shared outages of the run), the run's catalog, 60 s steps:

| Statistic | O1 | O2 | O3a | O3b | O4a | O4b |
| --- | --- | --- | --- | --- | --- | --- |
| H1 duty factor | 0.598 / 0.591 [0.497, 0.688] | 0.592 / 0.593 [0.534, 0.616] | 0.712 / 0.713 [0.668, 0.746] | 0.787 / 0.744 [0.671, 0.782] * | 0.676 / 0.655 [0.611, 0.699] | 0.485 / 0.492 [0.461, 0.515] |
| L1 duty factor | 0.515 / 0.497 [0.404, 0.554] | 0.575 / 0.576 [0.516, 0.606] | 0.758 / 0.750 [0.721, 0.776] | 0.774 / 0.747 [0.648, 0.791] | 0.691 / 0.697 [0.644, 0.735] | 0.682 / 0.661 [0.610, 0.690] |
| V1 duty factor |  |  | 0.764 / 0.762 [0.720, 0.782] | 0.760 / 0.737 [0.696, 0.771] |  | 0.710 / 0.723 [0.693, 0.752] |
| H1 locks | 244 / 228 [183, 261] | 430 / 442 [365, 489] | 328 / 317 [286, 350] | 260 / 254 [219, 286] | 534 / 502 [444, 550] | 699 / 662 [600, 720] |
| L1 locks | 328 / 310 [268, 356] | 667 / 645 [556, 737] | 391 / 396 [365, 432] | 229 / 256 [223, 284] | 425 / 442 [393, 488] | 530 / 507 [444, 544] |
| V1 locks |  |  | 509 / 500 [433, 551] | 399 / 424 [368, 457] |  | 544 / 516 [471, 554] |
| H1&L1 both UP | 0.386 / 0.343 [0.268, 0.408] | 0.443 / 0.425 [0.374, 0.446] | 0.586 / 0.571 [0.520, 0.611] | 0.659 / 0.600 [0.508, 0.653] * | 0.536 / 0.504 [0.465, 0.541] | 0.384 / 0.364 [0.321, 0.388] |
| No detector UP | 0.273 / 0.254 [0.189, 0.333] | 0.276 / 0.253 [0.237, 0.326] | 0.031 / 0.036 [0.030, 0.047] | 0.035 / 0.040 [0.029, 0.057] | 0.169 / 0.148 [0.126, 0.178] | 0.114 / 0.085 [0.074, 0.100] * |
| H1-L1 lock losses within 10 min | 28 / 18 [12, 26] * | 45 / 43 [33, 53] | 48 / 42 [33, 52] | 41 / 37 [29, 44] | 70 / 48 [42, 58] * | 77 / 56 [43, 66] * |

## Why the detectors are down together

Every outage is labeled by its cause at its start (planned break, scheduled exit, maintenance,
shared outage, earthquake, or unknown), and the hours with H1 and L1 both down are split by the
causes of the two outages. The hours of unknown origin at both sites are reproduced by independent
detectors; the joint downtime comes from causes the model has.

![H1-L1 joint downtime by cause, real vs simulated](figures/9_joint_downtime_causes.png)

Coincident lock losses (within 10 min) are log-confirmed scheduled exits taken together,
earthquakes that unlock both sites, and a few others, which independent losses reproduce:

![Coincident LIGO lock losses](figures/3_coincidences.png)

## A test on unseen data: the O4b holdout

All models are refitted on O4b up to 2024-10-31 only (condition presets with work-hours clocks and
templates, the schedule profile and triggered-exit rates, the earthquake-outage and maintenance
models without the O4b weeks after the cutoff, and the earthquake catalog of the training months),
and the rest of O4b (2024-11-01 to 2025-01-28, 89 days) is simulated 100 times:

| Statistic | Real | Simulated |
| --- | --- | --- |
| No detector UP | 9.0% | 8.0% [6.4, 11.2] |
| P(both DOWN)/indep. H1-L1 | 1.40 | 1.39 [1.21, 1.59] |
| Duty factor H1 | 0.56 | 0.61 [0.48, 0.66] |
| Duty factor L1 | 0.71 | 0.73 [0.67, 0.78] |
| Duty factor V1 | 0.67 | 0.74 [0.55, 0.79] |

Everything falls within the bands, although each detector was down a little more in the winter
months than the model trained on April-October expects.
