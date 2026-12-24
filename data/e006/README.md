# E006 Real-World Streaming Datasets (`data/e006/`)

This directory pins two canonical, public, privacy-free real-world concept-drift binary streaming benchmarks in deterministic gzip format (`gzip.GzipFile(filename="", compresslevel=9, mtime=0)`) so `genesis.e006` and CI `--check` run 100% offline using only the Python 3.12 standard library (`gzip`, `csv`, `hashlib`).

## 1. `elec.csv.gz` — Australian NSW Electricity Market (`Elec2`)

- **Original source**: M. Harries (1999), *"Splice-2 Comparative Evaluation: Electricity Pricing"*, University of New South Wales Technical Report UNSW-CSE-TR-9905.
- **Mirror snapshot**: `scikit-multiflow/streaming-datasets` (`elec.csv`, git blob SHA `575a243311a31bc1bfdc4b8c0c003082fa9a215f`).
- **Schema**: `45,312` half-hourly records (`944` days × `48` half-hours/day, May 1996 – December 1998), `6` continuous features (`period`, `nswprice`, `nswdemand`, `vicprice`, `vicdemand`, `transfer`) and binary target `class` (`1` = NSW price above moving 24-hour average, `0` = below/equal). Attributes `date` and `day` are excluded in this standard mirror.
- **Known dataset properties (documented upfront for honesty)**:
  1. Strong temporal label autocorrelation (~84% lag-1 persistence; Zliobaite 2013, *"How good is the Electricity benchmark for evaluating concept drift adaptation?"*). Therefore E006 includes an online-calibrated Markov-1 `persistence` baseline as a mandatory lower-bound anchor.
  2. In Harries (1999), the upstream numeric features were pre-scaled into `[0, 1]`; E006 nonetheless applies strictly causal online standardization inside all contextual models without using any dataset-level statistics.
  3. During early months, Victoria interconnector fields (`vicprice`, `vicdemand`, `transfer`) are constant placeholders before activating later in the stream, creating genuine structural covariate shift.
- **Integrity checksums**:
  - Compressed (`elec.csv.gz`): `687,545` bytes, SHA-256 `67a53c45ac6d607360377e81aa3d3fc9db8cd9ed6580d499ab49f10131e9fdcc`
  - Decompressed (`elec.csv`): `3,200,586` bytes, SHA-256 `cdf901433885f29eca6911f70c0eeafb50d90596c879c30c5b99f5a2e8e734ff`

## 2. `weather.csv.gz` — NOAA Offutt Air Force Base Daily Rain (`1949–1999`)

- **Original source**: US NOAA National Climatic Data Center observations at Offutt Air Force Base, Bellevue, Nebraska (1949–1999, US federal meteorological records), compiled as a concept-drift benchmark by R. Elwell & R. Polikar (2011), *"Incremental Learning of Concept Drift in Nonstationary Environments"*, IEEE Transactions on Neural Networks, 22(10), 1517–1531.
- **Mirror snapshot**: `scikit-multiflow/streaming-datasets` (`weather.csv`, git blob SHA `670545928c96fe9bd09f419497c98ee181228b5a`).
- **Schema**: `18,159` daily records (~49.7 years), `8` raw unscaled physical meteorological features (`feat_1`..`feat_8`: temperature, dew point, sea-level pressure, visibility, wind speed, max wind speed, max temperature, min temperature) and binary target `target` (`1` = rain, `0` = no rain).
- **Known dataset properties**:
  1. Class imbalance (~30% rain) with modest lag-1 autocorrelation (~68%–70%).
  2. Wildly different raw physical scales (e.g., sea-level pressure ~1015 mbar vs visibility ~10 miles) and strong feature correlations (e.g., temperature vs dew point), testing strictly causal online standardization and seasonal/multi-decade meteorological drift.
- **Integrity checksums**:
  - Compressed (`weather.csv.gz`): `231,817` bytes, SHA-256 `fa2d28112f3e973b730f0b5f15a208d1d469001e0ae3b2fc2ef968040805d943`
  - Decompressed (`weather.csv`): `772,138` bytes, SHA-256 `3c38f05bdc5c4cb115f122414c66976e3662c875d96d7199d9e47fc46aff150e`

## Strict Non-Overlapping Chronological Splits

| Dataset | Total rows | SANDBOX (exploration only) | DEV (`select()` only) | Held-out TEST (one-shot) | TEST evaluation blocks |
|---|---:|---:|---:|---:|---|
| `elec` | `45,312` | `[0, 5760)` (`5,760`) | `[5760, 11520)` (`5,760`) | `[11520, 45312)` (`33,792`) | `88` × `384` steps (8 days/block) |
| `weather` | `18,159` | `[0, 3159)` (`3,159`) | `[3159, 6159)` (`3,000`) | `[6159, 18159)` (`12,000`) | `60` × `200` steps (200 days/block) |
