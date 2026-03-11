from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DIR


def main():
    scores = pd.read_csv(PROCESSED_DIR / "transaction_risk_scores.csv")
    bands = pd.read_csv(PROCESSED_DIR / "fraud_risk_bands.csv")
    exposure = pd.read_csv(PROCESSED_DIR / "financial_exposure_summary.csv")
    action_plan = pd.read_csv(PROCESSED_DIR / "investigator_action_plan.csv")
    playbook = pd.read_csv(PROCESSED_DIR / "fraud_playbook_by_segment.csv")
    best_model = pd.read_csv(PROCESSED_DIR / "best_model_selection.csv")

    selected_model = best_model.loc[0, "selected_model"]

    total_transactions = int(exposure.loc[0, "total_transactions"])
    flagged_high_risk = int(exposure.loc[0, "flagged_high_risk"])
    estimated_exposure = float(exposure.loc[0, "estimated_exposure"])
    avg_risk_score = float(exposure.loc[0, "avg_risk_score"])

    confirmed_fraud_total = int(scores["actual_fraud"].sum())
    critical_count = int((scores["risk_band"] == "Critical").sum())
    high_count = int((scores["risk_band"] == "High").sum())
    medium_count = int((scores["risk_band"] == "Medium").sum())
    low_count = int((scores["risk_band"] == "Low").sum())
    minimal_count = int((scores["risk_band"] == "Minimal").sum())

    top_actions = (
        action_plan
        .sort_values("total_estimated_case_loss", ascending=False)
        .head(5)
        .copy()
    )

    top_playbooks = (
        playbook
        .sort_values("total_estimated_case_loss", ascending=False)
        .head(5)
        .copy()
    )

    strategy_summary = pd.DataFrame([
        {"metric": "Total transactions analyzed", "value": total_transactions},
        {"metric": "Confirmed fraud cases", "value": confirmed_fraud_total},
        {"metric": "Flagged high-risk transactions", "value": flagged_high_risk},
        {"metric": "Estimated fraud exposure", "value": round(estimated_exposure, 2)},
        {"metric": "Average fraud risk score", "value": round(avg_risk_score, 6)},
        {"metric": "Selected production model", "value": selected_model},
    ])

    summary_text = f"""
Fraud Detection Executive Summary

Total transactions analyzed: {total_transactions}
Confirmed fraud cases in scored population: {confirmed_fraud_total}
Selected production model: {selected_model}

Predicted fraud risk distribution:
- Critical: {critical_count}
- High: {high_count}
- Medium: {medium_count}
- Low: {low_count}
- Minimal: {minimal_count}

Fraud exposure summary:
- Flagged high-risk transactions: {flagged_high_risk}
- Estimated fraud exposure: ${estimated_exposure:,.2f}
- Average fraud risk score: {avg_risk_score:.6f}

Leadership interpretation:
The current fraud detection portfolio shows a highly concentrated risk profile, with a small number of high-confidence transactions accounting for a disproportionate share of estimated financial exposure. Fraud operations should focus immediate attention on top-priority cases with high probability scores and elevated transaction values, while maintaining lower-touch monitoring for low-confidence activity.

Recommended strategic actions:
1. Operationalize {selected_model} as the primary fraud scoring engine.
2. Prioritize P1 and P2 transactions for immediate fraud operations review.
3. Use the high-value suspicious transaction queue for rapid intervention on the most financially exposed cases.
4. Continue using anomaly detection as a secondary investigative signal rather than the primary decision engine.
5. Focus fraud-control resources on the playbook segments with the highest estimated case-loss concentration.
""".strip()

    summary_txt_path = PROCESSED_DIR / "executive_fraud_summary.txt"
    strategy_csv_path = PROCESSED_DIR / "fraud_strategy_summary.csv"
    top_playbooks_path = PROCESSED_DIR / "top_fraud_playbooks.csv"

    summary_txt_path.write_text(summary_text)
    strategy_summary.to_csv(strategy_csv_path, index=False)
    top_playbooks.to_csv(top_playbooks_path, index=False)

    print("Executive fraud summary generation complete.")
    print("\nSaved outputs:")
    print("-", summary_txt_path)
    print("-", strategy_csv_path)
    print("-", top_playbooks_path)

    print("\nExecutive summary:")
    print(summary_text)

    print("\nStrategy summary table:")
    print(strategy_summary)

    print("\nTop fraud playbooks:")
    print(top_playbooks)

    print("\nTop investigator actions:")
    print(top_actions)


if __name__ == "__main__":
    main()
