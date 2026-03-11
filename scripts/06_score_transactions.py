from pathlib import Path
import sys
import pickle
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DIR, MODELS_DIR


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def assign_risk_band(score):
    if score >= 0.90:
        return "Critical"
    elif score >= 0.70:
        return "High"
    elif score >= 0.40:
        return "Medium"
    elif score >= 0.20:
        return "Low"
    else:
        return "Minimal"


def main():

    # Load engineered transaction data
    model_input = pd.read_csv(PROCESSED_DIR / "model_input_dataset.csv")

    X = model_input.drop(columns=["target_fraud"])
    y = model_input["target_fraud"]

    # Load best model
    model = load_model(MODELS_DIR / "xgboost_model.pkl")

    # Generate fraud probabilities
    fraud_scores = model.predict_proba(X)[:, 1]

    scoring_df = pd.DataFrame({
        "transaction_id": np.arange(len(fraud_scores)),
        "fraud_probability": fraud_scores,
        "actual_fraud": y
    })

    scoring_df["risk_band"] = scoring_df["fraud_probability"].apply(assign_risk_band)

    scoring_df = scoring_df.sort_values(
        "fraud_probability",
        ascending=False
    )

    # High risk cases for investigators
    high_risk = scoring_df[scoring_df["fraud_probability"] >= 0.70]

    # Risk band summary
    band_summary = (
        scoring_df
        .groupby("risk_band")
        .agg(
            transactions=("transaction_id", "count"),
            fraud_cases=("actual_fraud", "sum"),
            avg_probability=("fraud_probability", "mean")
        )
        .reset_index()
        .sort_values("transactions", ascending=False)
    )

    # Estimated exposure
    exposure = pd.read_csv(PROCESSED_DIR / "fraud_transactions_clean.csv")

    exposure_df = scoring_df.merge(
        exposure[["Amount"]],
        left_index=True,
        right_index=True,
        how="left"
    )

    exposure_df["potential_fraud_loss"] = (
        exposure_df["fraud_probability"] * exposure_df["Amount"]
    )

    exposure_summary = pd.DataFrame({
        "total_transactions": [len(exposure_df)],
        "flagged_high_risk": [len(high_risk)],
        "estimated_exposure": [exposure_df["potential_fraud_loss"].sum()],
        "avg_risk_score": [exposure_df["fraud_probability"].mean()]
    })

    # Save outputs
    scoring_df.to_csv(
        PROCESSED_DIR / "transaction_risk_scores.csv",
        index=False
    )

    band_summary.to_csv(
        PROCESSED_DIR / "fraud_risk_bands.csv",
        index=False
    )

    high_risk.to_csv(
        PROCESSED_DIR / "high_risk_transactions.csv",
        index=False
    )

    exposure_summary.to_csv(
        PROCESSED_DIR / "financial_exposure_summary.csv",
        index=False
    )

    print("\nFraud scoring pipeline complete\n")

    print("Top high risk transactions:")
    print(scoring_df.head(10))

    print("\nRisk band distribution:")
    print(band_summary)

    print("\nExposure summary:")
    print(exposure_summary)


if __name__ == "__main__":
    main()
