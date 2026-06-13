"""
shap_analysis.py — SHAP explainability for the best Full LightGBM model.

Generates:
  - results/shap_summary.png — beeswarm plot
  - results/shap_top15.png — bar plot of top 15 features
  - results/shap_dependence_wind_stagnation.png
  - results/shap_dependence_festival_flag.png
  - Text summary of top 5 features driving PM2.5 spikes
"""

import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_model_and_data():
    """Load the best LightGBM model, feature names, and data."""
    model_path = RESULTS_DIR / "best_lgbm_model.joblib"
    features_path = RESULTS_DIR / "feature_names.json"
    data_path = PROCESSED_DIR / "chennai_features.csv"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train.py first."
        )

    model = joblib.load(model_path)

    with open(features_path, "r") as f:
        feature_names = json.load(f)

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to available features
    available = [f for f in feature_names if f in df.columns]
    X = df[available]

    return model, X, available


def generate_shap_summary(model, X, feature_names):
    """Generate SHAP beeswarm summary plot."""
    print("[SHAP] Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # For binary classification, shap_values may be a list of 2 arrays
    # We want the positive class (index 1)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    # --- Beeswarm plot ---
    print("[SHAP] Generating beeswarm summary plot...")
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(sv, X, feature_names=feature_names, show=False, max_display=20)
    plt.title("SHAP Summary — PM2.5 Spike Prediction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = RESULTS_DIR / "shap_summary.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {save_path}")

    # --- Bar plot (top 15) ---
    print("[SHAP] Generating top-15 feature importance bar plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(sv, X, feature_names=feature_names, plot_type="bar",
                      show=False, max_display=15)
    plt.title("Top 15 Features — Mean |SHAP Value|", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = RESULTS_DIR / "shap_top15.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {save_path}")

    return sv, explainer


def generate_dependence_plots(shap_values, X, feature_names):
    """Generate SHAP dependence plots for key features."""
    # Wind stagnation
    if "wind_stagnation" in feature_names:
        print("[SHAP] Generating dependence plot for wind_stagnation...")
        fig, ax = plt.subplots(figsize=(10, 6))
        idx = feature_names.index("wind_stagnation")
        shap.dependence_plot(
            idx, shap_values, X.values,
            feature_names=feature_names,
            show=False,
        )
        plt.title("SHAP Dependence — Wind Stagnation", fontsize=14, fontweight="bold")
        plt.tight_layout()
        save_path = RESULTS_DIR / "shap_dependence_wind_stagnation.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [SAVED] {save_path}")
    else:
        print("  [SKIP] wind_stagnation not in features")

    # Festival flag
    if "festival_flag" in feature_names:
        print("[SHAP] Generating dependence plot for festival_flag...")
        fig, ax = plt.subplots(figsize=(10, 6))
        idx = feature_names.index("festival_flag")
        shap.dependence_plot(
            idx, shap_values, X.values,
            feature_names=feature_names,
            show=False,
        )
        plt.title("SHAP Dependence — Festival Flag", fontsize=14, fontweight="bold")
        plt.tight_layout()
        save_path = RESULTS_DIR / "shap_dependence_festival_flag.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [SAVED] {save_path}")
    else:
        print("  [SKIP] festival_flag not in features")


def print_top_features_summary(shap_values, feature_names, top_n=5):
    """Print text summary of top features driving PM2.5 spikes."""
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    print("\n" + "=" * 60)
    print(f"TOP {top_n} FEATURES DRIVING PM2.5 SPIKES (by SHAP)")
    print("=" * 60)

    for i, (_, row) in enumerate(feature_importance.head(top_n).iterrows()):
        feature = row["feature"]
        importance = row["mean_abs_shap"]

        # Generate human-readable interpretation
        interpretation = _interpret_feature(feature)
        print(f"\n  {i+1}. {feature}")
        print(f"     Mean |SHAP|: {importance:.4f}")
        print(f"     Interpretation: {interpretation}")

    # Save to text file
    summary_path = RESULTS_DIR / "shap_top_features_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Top {top_n} Features Driving PM2.5 Spikes\n")
        f.write("=" * 50 + "\n\n")
        for i, (_, row) in enumerate(feature_importance.head(top_n).iterrows()):
            f.write(f"{i+1}. {row['feature']} (Mean |SHAP|: {row['mean_abs_shap']:.4f})\n")
            f.write(f"   {_interpret_feature(row['feature'])}\n\n")
    print(f"\n  [SAVED] Summary to {summary_path}")

    return feature_importance


def _interpret_feature(feature: str) -> str:
    """Generate a human-readable interpretation for a feature."""
    interpretations = {
        "lag_pm25_1d": "Yesterday's PM2.5 is the strongest predictor — spikes tend to persist.",
        "lag_pm25_2d": "PM2.5 from 2 days ago still shows strong autocorrelation.",
        "lag_pm25_3d": "PM2.5 from 3 days ago contributes to the persistence pattern.",
        "rolling_pm25_3d": "3-day average PM2.5 captures short-term pollution trends.",
        "rolling_pm25_7d": "Weekly average PM2.5 captures medium-term pollution patterns.",
        "rolling_pm25_14d": "Two-week trends in PM2.5 contribute to spike risk.",
        "rolling_pm25_30d": "Monthly PM2.5 baseline indicates seasonal pollution levels.",
        "wind_stagnation": "Low wind speed (<2 m/s) traps pollutants near the surface.",
        "wind_speed_10m_mean": "Higher wind disperses pollutants, reducing spike risk.",
        "wind_speed_10m_min": "Minimum wind speed indicates worst-case ventilation.",
        "humidity_wind_interaction": "High humidity + low wind creates stagnant, polluted air.",
        "festival_flag": "Festivals (esp. Deepavali) cause firework-driven PM2.5 spikes.",
        "deepavali_window": "The Deepavali period shows the highest PM2.5 spikes.",
        "days_to_nearest_festival": "Proximity to festivals increases spike probability.",
        "monsoon_flag": "Monsoon rains wash out particulates, reducing PM2.5.",
        "temperature_2m_mean": "Temperature affects atmospheric mixing and inversion layers.",
        "relative_humidity_2m_mean": "High humidity can trap particulates in moist air.",
        "precipitation_sum": "Rain washes out PM2.5, reducing spike likelihood.",
        "stagnant_hours": "More stagnant hours in a day means worse air quality.",
        "cloud_cover_mean": "Cloud cover affects solar radiation and atmospheric mixing.",
        "pm25_diff_1d": "Day-over-day PM2.5 change indicates trending direction.",
    }
    return interpretations.get(feature, "This feature contributes to PM2.5 spike prediction.")


def run_shap_analysis():
    """Full SHAP analysis pipeline."""
    print("=" * 60)
    print("SHAP EXPLAINABILITY ANALYSIS")
    print("=" * 60)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load model and data
    model, X, feature_names = load_model_and_data()
    print(f"[INFO] Model loaded with {len(feature_names)} features")
    print(f"[INFO] Data shape: {X.shape}")

    # Generate SHAP values and plots
    shap_values, explainer = generate_shap_summary(model, X, feature_names)

    # Dependence plots
    generate_dependence_plots(shap_values, X, feature_names)

    # Top features summary
    print_top_features_summary(shap_values, feature_names, top_n=5)

    print("\n" + "=" * 60)
    print("SHAP ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_shap_analysis()
