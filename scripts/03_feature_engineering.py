from pathlib import Path
import sys
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from config.settings import RAW_DATA_PATH, PROCESSED_DIR, TARGET_COLUMN


def assign_time_band(hour: int) -> str:
    if 0 <= hour < 6:
        return "Overnight"
    elif 6 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 18:
        return "Afternoon"
    return "Evening"


def assign_amount_band(amount: float) -> str:
    if amount < 10:
        return "Very Low"
    elif amount < 50:
        return "Low"
    elif amount < 200:
        return "Medium"
    elif amount < 1000:
        return "High"
    return "Very High"


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Time is seconds elapsed since first transaction
    df["hour_of_day"] = ((df["Time"] // 3600) % 24).astype(int)
    df["day_index"] = (df["Time"] // (3600 * 24)).astype(int)
    df["time_band"] = df["hour_of_day"].apply(assign_time_band)
    df["is_overnight"] = np.where(df["hour_of_day"].between(0, 5), 1, 0)

    return df


def build_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["log_amount"] = np.log1p(df["Amount"])
    df["amount_band"] = df["Amount"].apply(assign_amount_band)
    df["is_high_amount"] = np.where(df["Amount"] >= df["Amount"].quantile(0.95), 1, 0)

    # Robust z-score style standardization for amount
    amount_mean = df["Amount"].mean()
    amount_std = df["Amount"].std(ddof=0)
    if amount_std == 0:
        df["amount_zscore"] = 0
    else:
        df["amount_zscore"] = (df["Amount"] - amount_mean) / amount_std

    return df


def build_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # PCA features already exist, but we add some practical derived logic
    pca_cols = [c for c in df.columns if c.startswith("V")]

    df["pca_abs_sum"] = df[pca_cols].abs().sum(axis=1)
    df["pca_abs_mean"] = df[pca_cols].abs().mean(axis=1)
    df["pca_abs_max"] = df[pca_cols].abs().max(axis=1)

    # Simple anomaly-style thresholds
    df["is_extreme_pca"] = np.where(df["pca_abs_max"] >= df["pca_abs_max"].quantile(0.99), 1, 0)
    df["is_high_velocity_time"] = np.where(df["Time"] <= df["Time"].quantile(0.05), 1, 0)

    return df


def build_business_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["fraud_flag"] = np.where(df[TARGET_COLUMN] == 1, 1, 0)
    df["potential_loss_amount"] = np.where(df["fraud_flag"] == 1, df["Amount"], 0.0)
    df["risk_exposure_score"] = (
        df["log_amount"] * 0.4
        + df["amount_zscore"].clip(lower=-5, upper=5) * 0.2
        + df["is_high_amount"] * 0.2
        + df["is_extreme_pca"] * 0.2
    )

    return df


def build_model_input(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()

    # One-hot encode business-facing categorical features
    model_df = pd.get_dummies(
        model_df,
        columns=["time_band", "amount_band"],
        drop_first=True
    )

    # Remove explicit leakage and business-only columns
    drop_cols = [
        TARGET_COLUMN,
        "fraud_flag",
        "potential_loss_amount",
    ]
    existing_drop_cols = [c for c in drop_cols if c in model_df.columns]
    Xy = model_df.drop(columns=existing_drop_cols, errors="ignore")

    # Convert bool columns to ints if any exist
    bool_cols = Xy.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        Xy[bool_cols] = Xy[bool_cols].astype(int)

    Xy["target_fraud"] = df["fraud_flag"].values

    return Xy


def main():
    df = pd.read_csv(RAW_DATA_PATH)

    df = build_time_features(df)
    df = build_amount_features(df)
    df = build_behavioral_features(df)
    df = build_business_features(df)

    clean_output = PROCESSED_DIR / "fraud_transactions_clean.csv"
    feature_output = PROCESSED_DIR / "feature_matrix.csv"
    model_output = PROCESSED_DIR / "model_input_dataset.csv"

    df.to_csv(clean_output, index=False)

    model_input = build_model_input(df)
    model_input.to_csv(model_output, index=False)

    feature_cols = [
        "Time",
        "Amount",
        "hour_of_day",
        "day_index",
        "time_band",
        "log_amount",
        "amount_band",
        "is_high_amount",
        "amount_zscore",
        "pca_abs_sum",
        "pca_abs_mean",
        "pca_abs_max",
        "is_extreme_pca",
        "is_high_velocity_time",
        "risk_exposure_score",
        "fraud_flag",
        "potential_loss_amount",
    ]
    feature_matrix = df[feature_cols].copy()
    feature_matrix.to_csv(feature_output, index=False)

    print("Feature engineering complete.")
    print(f"Saved clean dataset to: {clean_output}")
    print(f"Saved feature matrix to: {feature_output}")
    print(f"Saved model input dataset to: {model_output}")
    print("\nClean dataset shape:", df.shape)
    print("Model input shape:", model_input.shape)
    print("\nFraud rate in engineered data:", round(df['fraud_flag'].mean() * 100, 4), "%")
    print("\nNon-numeric columns in model input:")
    print(model_input.select_dtypes(exclude=[np.number]).columns.tolist())
    print("\nFeature matrix preview:")
    print(feature_matrix.head())


if __name__ == "__main__":
    main()
