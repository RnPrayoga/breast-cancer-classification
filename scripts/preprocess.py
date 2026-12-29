#!/usr/bin/env python3
"""Preprocess raw UCI WDBC data into stratified train/test CSV splits."""

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"

BASE_FEATURES = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]

COLUMNS = (
    ["id", "diagnosis"]
    + [f"{f}_mean" for f in BASE_FEATURES]
    + [f"{f}_se" for f in BASE_FEATURES]
    + [f"{f}_worst" for f in BASE_FEATURES]
)


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    raw_path = ROOT / cfg["paths"]["raw_data"]
    out_dir = ROOT / cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path, header=None, names=COLUMNS)
    df["target"] = df["diagnosis"].map({"B": 0, "M": 1})
    if df["target"].isna().any():
        raise ValueError("Unexpected diagnosis labels found in raw data.")

    feature_cols = [c for c in COLUMNS if c not in ("id", "diagnosis")]
    clean_df = df[feature_cols + ["target"]].copy()

    train_df, test_df = train_test_split(
        clean_df,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=clean_df["target"],
    )

    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    summary = {
        "n_samples": int(len(clean_df)),
        "n_features": int(len(feature_cols)),
        "n_malignant": int((clean_df["target"] == 1).sum()),
        "n_benign": int((clean_df["target"] == 0).sum()),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "missing_values": int(clean_df.isna().sum().sum()),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Preprocessed {summary['n_samples']} samples -> train={summary['n_train']}, test={summary['n_test']}")


if __name__ == "__main__":
    main()
