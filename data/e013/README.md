# E013 Pinned Real-World Multi-Class Physical Concept-Drift Dataset (`gasdrift`)

## Source & Scientific Provenance
- **Dataset**: UCI Machine Learning Repository #224 — **Gas Sensor Array Drift Dataset** (Vergara et al., 2012, *Sensors and Actuators B: Chemical*, 166–167: 320–329; Rodriguez-Lujan et al., 2014).
- **Upstream URL**: `https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip`
- **Privacy & Licensing**: Publicly released physical laboratory measurements of 16 metal-oxide chemical gas sensors across 36 months (zero human subjects, zero PII; CC BY 4.0 / UCI public research benchmark).
- **Physical Drift Structure**: 13,910 gas-delivery measurements collected chronologically across 10 batches (`batch1.dat`–`batch10.dat`, Months 1–36) subject to irreversible chemical sensor poisoning, aging, and a 5-month power-off shock prior to `batch10` (3,600 balanced rows at Month 36). Furthermore, Gas 6 (Toluene, class `5`) disappears completely during Batches 3–5 (Months 12–16) and abruptly re-emerges in Batch 6, testing real-world dead-arm resurrection under 1-bit partial feedback.

## Deterministic Extraction & Within-Batch De-Grouping
1. **Strict Chronological Batch Order**: Batches `1` through `10` are concatenated in exact chronological order (`445, 1244, 1586, 161, 197, 2300, 3613, 294, 470, 3600` rows = `13,910` rows total).
2. **Eliminating Class-Grouping Order Leakage**: The raw UCI batch files list observations grouped consecutively by gas class (`adj_same ≈ 0.98–0.99`). To eliminate trivial Markov-1 label-persistence cheating while preserving 100% of cross-month physical drift, rows strictly within each batch `b ∈ {1..10}` are permuted deterministically via `random.Random(13000 + b).shuffle(batch_rows)` (zero cross-batch mixing).
3. **Canonical Physical Features (`d = 32`)**: Each of the 16 physical metal-oxide sensors (`s01..s16`) contributes its 2 primary steady-state physical readout features (`f_{8s+1} = DR` steady-state resistance change and `f_{8s+2} = |DR|/R0` normalized steady-state ratio) for `d = 32` raw features (zero PCA, zero label leakage, all 16 sensors retained).
4. **Classes (`C = 6`)**: Original 1-indexed gas labels `{1..6}` mapped to `0..5` (`0=Ethanol, 1=Ethylene, 2=Ammonia, 3=Acetaldehyde, 4=Acetone, 5=Toluene`).

## Strict Chronological Splits (Zero Overlap)
- `SANDBOX`: rows `[0, 1910)` (`1,910` rows; Batches 1–2 + prefix of Batch 3)
- `DEV`: rows `[1910, 4310)` (`2,400` rows; Batches 3–5 + prefix of Batch 6, spanning Toluene's disappearance & return)
- `TEST`: rows `[4310, 13910)` (`9,600` rows = `24 × 400` blocks; Batches 6–9 + full Month-36 post-power-off `batch10`)

## Dual SHA-256 Integrity Checksums
- File: `data/e013/gasdrift_13910.csv.gz`
- Compressed size: `2,198,008` bytes (`mtime=0`, `compresslevel=9`)
- Compressed SHA-256: `76d6a7677639e9ca506079aab6a3ae5a87d8c68bef994d20d2dfd8fa5c0d6bb6`
- Decompressed CSV size: `4,835,509` bytes (`13,910` data rows + 1 header row = `13,911` lines)
- Decompressed SHA-256: `4c1331d565c482fe088095a7e02d7e5a9ebe13f7a3a164118f748311a0c792b7`
