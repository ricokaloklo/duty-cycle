# Limitations

The following differences between the model and the real runs are known. Each was examined, and
none has a mechanism the data support well enough to add to the model; they are stated rather than
tuned away.

- **H1 and L1 are down together somewhat less often than in reality.** The ratio of their joint
  downtime to the independent value is low in O1, O3b, O4a and O4b with the condition presets
  (e.g. 1.42 [1.28, 1.61] simulated against 1.69 real in O4a). The joint downtime of unknown origin
  is reproduced; candidate mechanisms for the rest were tested and not supported: a seasonal cycle
  of storm episodes within a run, slower relocks when the other detector is already down, and
  storm episodes of different lengths in different runs.
- **The detectors are locked before the Tuesday maintenance more often than simulated**, most in O1
  and O3a (both LIGO detectors observing when the maintenance window opens in 0.67 and 0.89 of the
  weeks, against 0.44 and 0.65 simulated with the work-hours clocks). The clocks explain part of
  it; nothing in the data points to a mechanism for the rest. It mostly changes which cause an
  outage is attributed to, not how much downtime there is.
- **The O4b time with no detector observing is low** (8.3% [6.8, 10.0] simulated with the preset,
  11.4% real). Virgo's exits concentrated in times when both LIGO detectors were down (76% of the
  time of its triggered exits, against 34% simulated). A separate trigger rate for Virgo when both
  LIGO detectors are down is only marginally supported (one run); it should be added if a later run
  shows the same.
- **Some long storm episodes.** O4a's H1-L1 overlap in storm episodes is large (220 h against
  64 h [19, 173] simulated) because of a couple of very long episodes; the episode lengths of the
  runs are compatible with one distribution.
- **Anticorrelated detectors.** In O3, H1's weekly duty factor varied in the opposite direction to
  L1's and V1's (rank correlation -0.35 for H1-L1 in O3b), and the H1-V1 joint downtime in O3a was
  below the independent value (0.95). Every coupling in the model (shared conditions, earthquakes,
  storms, exits taken together or triggered) is positive, so it cannot produce this.
- **Drifts within a run** (improvement over a run, worse winters) are not modeled; a preset fitted
  on part of a run describes that part (see the O4b holdout in [Validation](validation.md)).
- **The earthquake response is pooled over the runs** and over-predicts H1's losses in O3, when H1
  had become less sensitive to earthquakes.
- **Detectors that do not exist yet** borrow everything a role carries (lock behavior, earthquake
  outages, exits) from today's detectors; their coordinates, earthquake response and maintenance
  must be given, and the defaults for the response are assumptions, not fits.
