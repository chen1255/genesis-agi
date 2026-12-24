# E010 Real-World Multi-Class Concept-Drift Datasets (`data/e010/`)

This directory pins two canonical, public, privacy-free **multi-class** real-world concept-drift streaming benchmarks in deterministic gzip format (`gzip.GzipFile(filename="", compresslevel=9, mtime=0)`) so `genesis.e010` and CI `--check` run 100% offline using only the Python 3.12 standard library.

## 1. `covtype_36k.csv.gz` — US Forest Service Covertype (`C = 7` classes, `d = 12`)

- **Original source**: J. A. Blackard & D. J. Dean (2000), *"Comparative Accuracies of Artificial Neural Networks and Discriminant Analysis in Predicting Forest Cover Types from Cartographic Variables"*, Computers and Electronics in Agriculture 24(3), 131–151 (USFS Roosevelt National Forest ecological survey, UCI ML Repository).
- **Mirror snapshot**: `scikit-multiflow/streaming-datasets` (`covtype.csv`, git blob SHA `9a8b507313c41835cba680f25bc62c687277477e`), contiguous chronological prefix of the first `36,000` rows.
- **Lossless compact schema (`d = 12`, `C = 7`)**: The `10` continuous topographic features (`Elevation`, `Aspect`, `Slope`, `Horizontal_Distance_To_Hydrology`, `Vertical_Distance_To_Hydrology`, `Horizontal_Distance_To_Roadways`, `Hillshade_9am`, `Hillshade_Noon`, `Hillshade_3pm`, `Horizontal_Distance_To_Fire_Points`), plus the mutually exclusive `4` one-hot `Wilderness_Area` columns losslessly encoded as integer `Wilderness_Area ∈ {0..3}` and `40` mutually exclusive one-hot `Soil_Type` columns losslessly encoded as integer `Soil_Type ∈ {0..39}` (verified `0` one-hot violations across all `36,000` rows), with zero-indexed `Cover_Type ∈ {0..6}`.
- **Known drift property**: Rows `0..15,119` follow the balanced UCI training partition (`2,160` per class), followed at row `15,120` by a severe real-world geospatial/ecological regime shift into the imbalanced USFS forest survey — directly challenging held-out TEST (`[12000, 36000)`) with a real class-prior and spatial concept shift.
- **Integrity checksums**:
  - Compressed (`covtype_36k.csv.gz`): `583,025` bytes, SHA-256 `be90e6a5f210abfc6a5c73d8079e53f02f285e9bc1d2eaf48dccacdb24cc939a`
  - Decompressed (`covtype_36k.csv`): `1,657,196` bytes, SHA-256 `815912e2f98e52a09f4313425717143c237c81f3a0c0fd4567916c850b079bae`

## 2. `rialto_30k.csv.gz` — Venetian Rialto Bridge Timelapse (`C = 10` classes, `d = 27`)

- **Original source**: V. Losing, B. Hammer & H. Wersing (2016), *"KNN Classifier with Self Adjusting Memory for Heterogeneous Concept Drift"*, IEEE ICDM 2016, pp. 291–300. Continuous 20-day webcam timelapse of 10 buildings along the Grand Canal in Venice under real sunlight, shadow, cloud, and weather drift.
- **Mirror snapshot**: `ogozuacik/concept-drift-datasets-scikit-multiflow` (`real-world/rialto.csv`, git blob SHA `12ac06321b0586d664e29840ceb81d87eff32972`), contiguous chronological prefix of the first `30,000` rows (`3,000` consecutive timelapse frames × `10` building crops per frame).
- **Hygiene & schema (`d = 27`, `C = 10`)**: In the raw CSV, every 10-row webcam frame enumerates the 10 buildings in fixed order `0, 1, ..., 9` (verified `0` exceptions). To remove this trivial lag-1 Markov enumeration shortcut while preserving 100% of the chronological multi-day visual drift, the 10 crops **within each individual frame only** were deterministically permuted with `random.Random(1010)` and continuous RGB histogram features formatted to 6 significant digits (`%.6g`). Target `target ∈ {0..9}`.
- **Integrity checksums**:
  - Compressed (`rialto_30k.csv.gz`): `989,706` bytes, SHA-256 `aa5c1f045a93d6bd36ff57d1b608f583dac57a4496dffcc5440a35c8a55680fb`
  - Decompressed (`rialto_30k.csv`): `3,911,162` bytes, SHA-256 `d10af675501f981088beac130f141b73d588b9722ce965b72ac068d2ae2fc02d`

## Strict Non-Overlapping Chronological Splits

| Dataset | Classes ($C$) | Features ($d$) | Total rows | SANDBOX (exploration only) | DEV (`select()` only) | Held-out TEST (one-shot) | TEST blocks |
|---|---:|---:|---:|---:|---:|---:|---|
| `covtype` | `7` | `12` | `36,000` | `[0, 6000)` (`6,000`) | `[6000, 12000)` (`6,000`) | `[12000, 36000)` (`24,000`) | `60 × 400` |
| `rialto` | `10` | `27` | `30,000` | `[0, 5000)` (`5,000`) | `[5000, 10000)` (`5,000`) | `[10000, 30000)` (`20,000`) | `50 × 400` |
