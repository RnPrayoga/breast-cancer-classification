#!/usr/bin/env python3
"""Train classification models, evaluate on test split, and run threshold sensitivity analysis."""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"


def build_models(cfg: dict) -> dict[str, Pipeline]:
    seed = cfg["random_state"]
    mcfg = cfg["models"]
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=mcfg["logistic_regression"]["max_iter"], random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=mcfg["random_forest"]["n_estimators"], random_state=seed)),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=mcfg["svm_rbf"]["C"], probability=True, random_state=seed)),
        ]),
        "Gradient Boosting": Pipeline([
            ("clf", GradientBoostingClassifier(
                n_estimators=mcfg["gradient_boosting"]["n_estimators"],
                learning_rate=mcfg["gradient_boosting"]["learning_rate"],
                random_state=seed,
            )),
        ]),
    }


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    proc_dir = ROOT / cfg["paths"]["processed_dir"]
    res_dir = ROOT / cfg["paths"]["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(proc_dir / "train.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "target"]
    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]

    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["random_state"])
    models = build_models(cfg)

    metrics_rows = []
    pred_df = pd.DataFrame({"y_true": y_test.values})
    fitted_models = {}

    for name, pipe in models.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")

        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        pred_df[name] = y_prob
        metrics_rows.append({
            "model": name,
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

    metrics_df = pd.DataFrame(metrics_rows).sort_values("test_roc_auc", ascending=False)
    metrics_df.to_csv(res_dir / "model_metrics.csv", index=False)
    pred_df.to_csv(res_dir / "test_predictions.csv", index=False)

    # Threshold sensitivity for the top-performing model
    best_model_name = metrics_df.iloc[0]["model"]
    best_probs = pred_df[best_model_name].values
    thresh_rows = []
    for t in cfg["thresholds"]:
        y_hat = (best_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_hat).ravel()
        thresh_rows.append({
            "model": best_model_name,
            "threshold": float(t),
            "accuracy": round(float(accuracy_score(y_test, y_hat)), 4),
            "precision": round(float(precision_score(y_test, y_hat)), 4),
            "recall": round(float(recall_score(y_test, y_hat)), 4),
            "f1": round(float(f1_score(y_test, y_hat)), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })
    pd.DataFrame(thresh_rows).to_csv(res_dir / "threshold_sensitivity.csv", index=False)

    # Feature importance from Random Forest
    rf_clf = fitted_models["Random Forest"].named_steps["clf"]
    fi_df = (
        pd.DataFrame({"feature": feature_cols, "importance": rf_clf.feature_importances_})
        .sort_values("importance", ascending=False)
    )
    fi_df.to_csv(res_dir / "feature_importance.csv", index=False)

    print("Evaluation complete. Top model:", best_model_name)
    print(metrics_df[["model", "cv_roc_auc_mean", "test_roc_auc", "test_f1", "test_recall"]].to_string(index=False))


if __name__ == "__main__":
    main()
