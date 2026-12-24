# E008 Fresh Real-World Streaming Dataset (`data/e008/`)

Alongside E006's `data/e006/elec.csv.gz` and `data/e006/weather.csv.gz`, E008 pins a third, previously unseen public real-world binary streaming benchmark in deterministic gzip format (`gzip.GzipFile(filename="", compresslevel=9, mtime=0)`) so `genesis.e008` and CI `--check` run 100% offline with zero third-party dependencies.

## `airlines_48k.csv.gz` — US Commercial Flight Delays (Chronological 48,000-Flight Prefix)

- **Original source**: Elena Ikonomovska's Airlines flight-delay benchmark (derived from public US Department of Transportation BTS flight schedule/delay records), as standardized in H. M. Gomes et al. (2017), *"Adaptive Random Forests for Evolving Data Stream Classification"*, Machine Learning 106, 1469–1495.
- **Mirror snapshot**: `scikit-multiflow/streaming-datasets` (`airlines.csv`, git blob SHA `28a51e7c6cc805379ebf9e4ee530f83c7c7f2b3a`), contiguous chronological prefix of the first `48,000` data rows (`lines 0..48000` including header) to keep repository footprint compact (`402 KB` gzipped).
- **Schema**: `7` numeric/encoded features (`Airline`, `Flight`, `AirportFrom`, `AirportTo`, `DayOfWeek`, `Time`, `Length`) and binary target `Delay` (`1` = delayed, `0` = on time). Note: `Airline`, `Flight`, `AirportFrom`, and `AirportTo` are integer-coded categorical IDs; E008 intentionally applies the exact same generic causal normalizer without dataset-specific feature engineering, creating a harsh low-SNR imbalanced stress test for online active learning calibration.
- **Strict Non-Overlapping Chronological Splits**:
  - `SANDBOX` (exploration only): `[0, 6000)` (`6,000` rows)
  - `DEV` (`select()` only): `[6000, 12000)` (`6,000` rows = `15` × `400` blocks)
  - `TEST` (one-shot held-out): `[12000, 48000)` (`36,000` rows = `90` × `400` blocks)
- **Integrity checksums**:
  - Compressed (`airlines_48k.csv.gz`): `402,788` bytes, SHA-256 `e930e7c83ff11763eba07603291ca3349e390c9adb6a2db2222526a799e3db2d`
  - Decompressed (`airlines_48k.csv`): `1,260,358` bytes, SHA-256 `60a5515acb5b0b511cfaa8cfcfc730421501764e21ad9969a3aef4b9cfb47f1d`
