# Data Dictionary — Breast Cancer Wisconsin (Diagnostic)

- **Source:** UCI Machine Learning Repository (`wdbc.data`), 569 rows, 32 columns (no header in raw file).
- **License:** CC BY 4.0.

## Columns
1. `id`: Unique sample identifier (excluded from modeling).
2. `diagnosis`: Target label — `M` (malignant, encoded as `1`) or `B` (benign, encoded as `0`).
3. **30 numeric features** computed from digitized images of fine needle aspirate (FNA) of a breast mass — 10 base measurements (`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave_points`, `symmetry`, `fractal_dimension`), each recorded as `_mean`, `_se` (standard error), and `_worst` (mean of three largest values).
