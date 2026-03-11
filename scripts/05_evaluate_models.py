from pathlib import Path
import sys
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DIR, MODELS_DIR


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def fraud_capture_at_k(df: pd.DataFrame, score_col: str, actual_col: str, k_values=None) -> pd.DataFrame:
    if k_values is None:
        k_values = [50, 100, 250, 500, 1000]

    ranked = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    total_fraud = ranked[actual_col].sum()

    rows = []
    for k in k_values:
        subset = ranked.head(k)
        captured_fraud = subset[actual_col].sum()
        capture_rate = captured_fraud / total_fraud if total_fraud > 0 else 0.0

        rows.append({
            "k": k,
            "captured_fraud": int(captured_fraud),
            "total_fraud_in_test": int(total_fraud),
            "capture_rate": round(capture_rate, 4),
        })

    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(PROCESSED_DIR / "model_input_dataset.csv")

    X = df.drop(columns=["target_fraud"])
    y = df["target_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model_files = {
        "logistic_regression": MODELS_DIR / "logistic_regression_model.pkl",
        "random_forest": MODELS_DIR / "random_forest_model.pkl",
        "xgboost": MODELS_DIR / "xgboost_model.pkl",
    }

    metrics_rows = []
    confusion_rows = []
    capture_rows = []

    for model_name, model_path in model_files.items():
        model = load_pickle(model_path)

        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        auc = roc_auc_score(y_test, y_proba)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        metrics_rows.append({
            "model_name": model_name,
            "roc_auc": round(auc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
        })

        confusion_rows.append({
            "model_name": model_name,
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        })

        capture_df = fraud_capture_at_k(
            pd.DataFrame({
                "actual_fraud": y_test.values,
                "score": y_proba,
            }),
            score_col="score",
            actual_col="actual_fraud",
        )
        capture_df["model_name"] = model_name
        capture_rows.append(capture_df)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("roc_auc", ascending=False)
    confusion_df = pd.DataFrame(confusion_rows)
    fraud_capture_df = pd.concat(capture_rows, ignore_index=True)

    # Isolation Forest evaluation
    iso_bundle = load_pickle(MODELS_DIR / "isolation_forest_model.pkl")
    anomaly_scores_df = pd.read_csv(PROCESSED_DIR / "anomaly_scores_test.csv")

    anomaly_capture_df = fraud_capture_at_k(
        anomaly_scores_df,
        score_col="anomaly_score",
        actual_col="actual_fraud",
    )
    anomaly_capture_df["model_name"] = "isolation_forest"

    top_100_anomaly = anomaly_scores_df.head(100)
    anomaly_summary = pd.DataFrame([{
        "model_name": "isolation_forest",
        "top_100_fraud_count": int(top_100_anomaly["actual_fraud"].sum()),
        "top_100_precision": round(top_100_anomaly["actual_fraud"].mean(), 4),
        "top_500_fraud_count": int(anomaly_scores_df.head(500)["actual_fraud"].sum()),
        "top_500_precision": round(anomaly_scores_df.head(500)["actual_fraud"].mean(), 4),
    }])

    # Select best model based on ROC AUC, with recall as secondary signal
    best_model = metrics_df.sort_values(["roc_auc", "recall"], ascending=[False, False]).iloc[0]["model_name"]

    best_model_summary = pd.DataFrame([{
        "selected_model": best_model,
        "selection_basis": "Highest ROC AUC on holdout set with recall as secondary decision factor",
    }])

    metrics_path = PROCESSED_DIR / "model_performance_metrics.csv"
    confusion_path = PROCESSED_DIR / "confusion_matrix_summary.csv"
    capture_path = PROCESSED_DIR / "fraud_capture_at_k.csv"
    anomaly_summary_path = PROCESSED_DIR / "anomaly_detection_summary.csv"
    best_model_path = PROCESSED_DIR / "best_model_selection.csv"

    metrics_df.to_csv(metrics_path, index=False)
    confusion_df.to_csv(confusion_path, index=False)
    fraud_capture_df.to_csv(capture_path, index=False)
    anomaly_summary.to_csv(anomaly_summary_path, index=False)
    best_model_summary.to_csv(best_model_path, index=False)

    print("Fraud model evaluation complete.")
    print("\nPerformance metrics:")
    print(metrics_df)
    print("\nConfusion matrix summary:")
    print(confusion_df)
    print("\nFraud capture at K:")
    print(fraud_capture_df.head(15))
    print("\nAnomaly detection summary:")
    print(anomaly_summary)
    print("\nBest model:")
    print(best_model_summary)

    print("\nSaved outputs:")
    print("-", metrics_path)
    print("-", confusion_path)
    print("-", capture_path)
    print("-", anomaly_summary_path)
    print("-", best_model_path)


if __name__ == "__main__":
    main()
