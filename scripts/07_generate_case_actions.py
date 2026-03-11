from pathlib import Path
import sys
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DIR


def assign_alert_priority(row: pd.Series) -> str:
    score = row["fraud_probability"]
    amount = row["Amount"]
    anomaly_score = row.get("anomaly_score", 0)

    if score >= 0.95 and amount >= 500:
        return "P1"
    elif score >= 0.90:
        return "P2"
    elif score >= 0.70 and amount >= 100:
        return "P2"
    elif score >= 0.70:
        return "P3"
    elif anomaly_score >= 0.10:
        return "P3"
    return "P4"


def assign_case_action(row: pd.Series) -> str:
    score = row["fraud_probability"]
    amount = row["Amount"]
    priority = row["alert_priority"]

    if score >= 0.98 and amount >= 250:
        return "Immediate block and investigator escalation"
    elif score >= 0.95:
        return "Hold transaction and open fraud case"
    elif score >= 0.80 and amount >= 100:
        return "Manual review within 1 hour"
    elif priority == "P3":
        return "Queue for analyst review"
    return "Monitor only"


def assign_review_channel(row: pd.Series) -> str:
    action = row["case_action"]

    if "Immediate block" in action:
        return "Fraud Operations Lead"
    elif "Hold transaction" in action:
        return "Fraud Investigation Team"
    elif "Manual review" in action:
        return "Fraud Analyst Queue"
    elif "Queue for analyst review" in action:
        return "Tier 2 Review"
    return "Monitoring Queue"


def assign_value_band(amount: float) -> str:
    if amount >= 1000:
        return "Very High Value"
    elif amount >= 250:
        return "High Value"
    elif amount >= 75:
        return "Medium Value"
    return "Low Value"


def main():
    scores = pd.read_csv(PROCESSED_DIR / "transaction_risk_scores.csv")
    clean_df = pd.read_csv(PROCESSED_DIR / "fraud_transactions_clean.csv")
    anomaly_df = pd.read_csv(PROCESSED_DIR / "anomaly_scores_test.csv")

    # merge amount and engineered business fields back in
    case_df = scores.merge(
        clean_df[["Amount", "risk_exposure_score", "potential_loss_amount"]],
        left_index=True,
        right_index=True,
        how="left"
    )

    # bring in anomaly signal where available
    anomaly_small = anomaly_df[["row_index", "anomaly_score"]].copy()
    anomaly_small = anomaly_small.rename(columns={"row_index": "transaction_id"})

    case_df = case_df.merge(
        anomaly_small,
        on="transaction_id",
        how="left"
    )

    case_df["anomaly_score"] = case_df["anomaly_score"].fillna(0.0)
    case_df["transaction_value_band"] = case_df["Amount"].apply(assign_value_band)
    case_df["estimated_case_loss"] = (case_df["fraud_probability"] * case_df["Amount"]).round(2)

    case_df["alert_priority"] = case_df.apply(assign_alert_priority, axis=1)
    case_df["case_action"] = case_df.apply(assign_case_action, axis=1)
    case_df["review_channel"] = case_df.apply(assign_review_channel, axis=1)

    # main queue
    fraud_case_queue = case_df[[
        "transaction_id",
        "fraud_probability",
        "risk_band",
        "Amount",
        "transaction_value_band",
        "estimated_case_loss",
        "risk_exposure_score",
        "anomaly_score",
        "alert_priority",
        "case_action",
        "review_channel",
        "actual_fraud",
    ]].copy()

    fraud_case_queue = fraud_case_queue.sort_values(
        ["alert_priority", "fraud_probability", "estimated_case_loss"],
        ascending=[True, False, False]
    )

    # high value suspicious subset
    high_value_suspicious = fraud_case_queue.loc[
        (fraud_case_queue["fraud_probability"] >= 0.70) &
        (fraud_case_queue["Amount"] >= 250)
    ].copy()

    # investigator action summary
    investigator_action_plan = (
        fraud_case_queue
        .groupby(["alert_priority", "case_action", "review_channel"], as_index=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            total_estimated_case_loss=("estimated_case_loss", "sum"),
            avg_fraud_probability=("fraud_probability", "mean"),
            confirmed_fraud_cases=("actual_fraud", "sum"),
        )
        .sort_values(["alert_priority", "total_estimated_case_loss"], ascending=[True, False])
    )

    # playbook by segment
    fraud_playbook = (
        fraud_case_queue
        .groupby(["risk_band", "transaction_value_band", "case_action"], as_index=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            total_estimated_case_loss=("estimated_case_loss", "sum"),
            avg_fraud_probability=("fraud_probability", "mean"),
            confirmed_fraud_cases=("actual_fraud", "sum"),
        )
        .sort_values("total_estimated_case_loss", ascending=False)
    )

    # save
    fraud_case_queue.to_csv(PROCESSED_DIR / "fraud_case_queue.csv", index=False)
    high_value_suspicious.to_csv(PROCESSED_DIR / "high_value_suspicious_transactions.csv", index=False)
    investigator_action_plan.to_csv(PROCESSED_DIR / "investigator_action_plan.csv", index=False)
    fraud_playbook.to_csv(PROCESSED_DIR / "fraud_playbook_by_segment.csv", index=False)

    print("Fraud case action generation complete.\n")

    print("Top fraud case queue:")
    print(fraud_case_queue.head(10))

    print("\nHigh value suspicious transactions:")
    print(high_value_suspicious.head(10))

    print("\nInvestigator action plan:")
    print(investigator_action_plan.head(10))

    print("\nFraud playbook by segment:")
    print(fraud_playbook.head(10))


if __name__ == "__main__":
    main()
