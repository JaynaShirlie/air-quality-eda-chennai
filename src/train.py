"""
train.py — Train and compare three models for PM2.5 spike prediction.

Models:
  1. Baseline LightGBM — weather + temporal features only
  2. Full LightGBM — all engineered features + Optuna tuning
  3. LSTM — 24-step (daily) sequence model

Evaluation: TimeSeriesSplit(n_splits=5)
Metrics: F1, Precision, Recall, ROC-AUC
"""

import pandas as pd
import numpy as np
import warnings
import json
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    classification_report, confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import joblib

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

TARGET_COL = "pm25_spike"

# Feature groups
WEATHER_FEATURES = [
    "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
    "relative_humidity_2m_mean", "relative_humidity_2m_min", "relative_humidity_2m_max",
    "precipitation_sum", "precipitation_max",
    "wind_speed_10m_mean", "wind_speed_10m_min", "wind_speed_10m_max",
    "wind_direction_10m_mean", "cloud_cover_mean",
]

TEMPORAL_FEATURES = [
    "day_of_week", "month", "quarter", "is_weekend",
    "day_of_year", "dow_sin", "dow_cos", "month_sin", "month_cos",
]

TRAFFIC_FEATURES = [
    "is_rush_hour_proxy", "is_night_stagnation", "stagnant_hours",
]

WEATHER_DERIVED_FEATURES = [
    "wind_stagnation", "monsoon_flag",
    "rolling_rainfall_7d", "rolling_rainfall_3d",
    "rolling_pm25_3d", "rolling_pm25_7d", "rolling_pm25_14d", "rolling_pm25_30d",
    "lag_pm25_1d", "lag_pm25_2d", "lag_pm25_3d", "lag_pm25_7d", "lag_pm25_14d",
    "pm25_diff_1d", "pm25_diff_3d",
    "temp_range", "humidity_wind_interaction",
    "rainy_hours",
]

FESTIVAL_FEATURES = [
    "festival_flag", "days_to_nearest_festival", "near_festival",
    "deepavali_window", "public_holiday",
]

# Baseline: weather + temporal only
BASELINE_FEATURES = WEATHER_FEATURES + TEMPORAL_FEATURES

# Full: all features
FULL_FEATURES = (
    WEATHER_FEATURES + TEMPORAL_FEATURES +
    TRAFFIC_FEATURES + WEATHER_DERIVED_FEATURES + FESTIVAL_FEATURES
)

# LSTM input channels
LSTM_CHANNELS = ["PM2.5", "wind_speed_10m_mean", "relative_humidity_2m_mean", "temperature_2m_mean"]
LSTM_SEQUENCE_LENGTH = 24  # 24 days lookback


def _filter_available_features(df: pd.DataFrame, feature_list: list) -> list:
    """Return only features that actually exist in the DataFrame."""
    available = [f for f in feature_list if f in df.columns]
    missing = [f for f in feature_list if f not in df.columns]
    if missing:
        print(f"  [WARNING] Missing features: {missing}")
    return available


def evaluate_metrics(y_true, y_pred, y_prob=None):
    """Compute classification metrics."""
    metrics = {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    else:
        metrics["roc_auc"] = 0.0
    return metrics


# ============================================================
# Model 1: Baseline LightGBM
# ============================================================

def train_baseline_lgbm(df: pd.DataFrame) -> dict:
    """Train baseline LightGBM with weather + temporal features only."""
    print("\n" + "=" * 60)
    print("MODEL 1: Baseline LightGBM (Weather + Temporal)")
    print("=" * 60)

    features = _filter_available_features(df, BASELINE_FEATURES)
    X = df[features].values
    y = df[TARGET_COL].values

    tscv = TimeSeriesSplit(n_splits=5)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Handle class imbalance
        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        scale_pos = n_neg / max(n_pos, 1)

        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            min_child_samples=20,
            scale_pos_weight=scale_pos,
            random_state=42,
            verbosity=-1,
            force_col_wise=True,
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.log_evaluation(period=0)],
        )

        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        metrics = evaluate_metrics(y_val, y_pred, y_prob)
        fold_metrics.append(metrics)
        print(f"  Fold {fold+1}: F1={metrics['f1']:.4f}, Prec={metrics['precision']:.4f}, "
              f"Rec={metrics['recall']:.4f}, AUC={metrics['roc_auc']:.4f}")

    avg = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    std = {k: np.std([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    print(f"\n  [MEAN] F1={avg['f1']:.4f}±{std['f1']:.4f}, "
          f"Prec={avg['precision']:.4f}±{std['precision']:.4f}, "
          f"Rec={avg['recall']:.4f}±{std['recall']:.4f}, "
          f"AUC={avg['roc_auc']:.4f}±{std['roc_auc']:.4f}")

    return {"model_name": "Baseline LightGBM", "avg": avg, "std": std, "fold_metrics": fold_metrics}


# ============================================================
# Model 2: Full LightGBM with Optuna
# ============================================================

def _optuna_objective(trial, X, y, tscv):
    """Optuna objective for LightGBM hyperparameter tuning."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": 42,
        "verbosity": -1,
        "force_col_wise": True,
    }

    f1_scores = []
    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        params["scale_pos_weight"] = n_neg / max(n_pos, 1)

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.log_evaluation(period=0), lgb.early_stopping(50, verbose=False)],
        )
        y_pred = model.predict(X_val)
        f1_scores.append(f1_score(y_val, y_pred, zero_division=0))

    return np.mean(f1_scores)


def train_full_lgbm(df: pd.DataFrame, n_optuna_trials: int = 50) -> dict:
    """Train full LightGBM with all features + Optuna tuning."""
    print("\n" + "=" * 60)
    print("MODEL 2: Full LightGBM (All Features + Optuna)")
    print("=" * 60)

    features = _filter_available_features(df, FULL_FEATURES)
    X = df[features].values
    y = df[TARGET_COL].values
    feature_names = features

    tscv = TimeSeriesSplit(n_splits=5)

    # --- Optuna hyperparameter tuning ---
    best_params = None
    if HAS_OPTUNA and n_optuna_trials > 0:
        print(f"\n  [OPTUNA] Running {n_optuna_trials} trials...")
        study = optuna.create_study(direction="maximize", study_name="lgbm_full")
        study.optimize(
            lambda trial: _optuna_objective(trial, X, y, tscv),
            n_trials=n_optuna_trials,
            show_progress_bar=False,
        )
        best_params = study.best_params
        print(f"  [OPTUNA] Best F1: {study.best_value:.4f}")
        print(f"  [OPTUNA] Best params: {best_params}")
    else:
        print("  [INFO] Optuna not available or n_trials=0, using defaults")
        best_params = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
        }

    # --- Final evaluation with best params ---
    print("\n  [EVAL] Final evaluation with best params...")
    fold_metrics = []
    best_model = None
    best_f1 = -1

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos

        model = lgb.LGBMClassifier(
            **best_params,
            scale_pos_weight=n_neg / max(n_pos, 1),
            random_state=42,
            verbosity=-1,
            force_col_wise=True,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.log_evaluation(period=0), lgb.early_stopping(50, verbose=False)],
        )

        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        metrics = evaluate_metrics(y_val, y_pred, y_prob)
        fold_metrics.append(metrics)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = model

        print(f"  Fold {fold+1}: F1={metrics['f1']:.4f}, Prec={metrics['precision']:.4f}, "
              f"Rec={metrics['recall']:.4f}, AUC={metrics['roc_auc']:.4f}")

    avg = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    std = {k: np.std([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    print(f"\n  [MEAN] F1={avg['f1']:.4f}±{std['f1']:.4f}, "
          f"Prec={avg['precision']:.4f}±{std['precision']:.4f}, "
          f"Rec={avg['recall']:.4f}±{std['recall']:.4f}, "
          f"AUC={avg['roc_auc']:.4f}±{std['roc_auc']:.4f}")

    # Save best model and feature importance
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = RESULTS_DIR / "best_lgbm_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"  [SAVE] Best model saved to {model_path}")

    # Feature importance
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": best_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    print("\n  Top 15 features by importance:")
    for _, row in importance.head(15).iterrows():
        print(f"    {row['feature']}: {row['importance']}")

    # Save feature names for SHAP
    with open(RESULTS_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f)

    # Save best params
    with open(RESULTS_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    return {
        "model_name": "Full LightGBM",
        "avg": avg, "std": std,
        "fold_metrics": fold_metrics,
        "best_model": best_model,
        "feature_names": feature_names,
        "best_params": best_params,
    }


# ============================================================
# Model 3: LSTM
# ============================================================

class PM25SequenceDataset(Dataset):
    """PyTorch Dataset for LSTM sequences."""

    def __init__(self, X, y, seq_len=24):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        x_seq = self.X[idx:idx + self.seq_len]
        y_val = self.y[idx + self.seq_len]
        return x_seq, y_val


class LSTMClassifier(nn.Module):
    """2-layer LSTM for binary classification."""

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.fc(last_hidden).squeeze(-1)


def train_lstm(df: pd.DataFrame) -> dict:
    """Train LSTM model on PM2.5 sequences."""
    if not HAS_TORCH:
        print("\n[WARNING] PyTorch not installed — skipping LSTM")
        return {
            "model_name": "LSTM",
            "avg": {"f1": 0, "precision": 0, "recall": 0, "roc_auc": 0},
            "std": {"f1": 0, "precision": 0, "recall": 0, "roc_auc": 0},
            "fold_metrics": [],
        }

    print("\n" + "=" * 60)
    print("MODEL 3: LSTM (24-day Sequence)")
    print("=" * 60)

    channels = _filter_available_features(df, LSTM_CHANNELS)
    if not channels:
        print("  [ERROR] No LSTM channels available")
        return {
            "model_name": "LSTM",
            "avg": {"f1": 0, "precision": 0, "recall": 0, "roc_auc": 0},
            "std": {"f1": 0, "precision": 0, "recall": 0, "roc_auc": 0},
            "fold_metrics": [],
        }

    # Prepare data
    X_raw = df[channels].values
    y_raw = df[TARGET_COL].values

    # Normalize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    seq_len = min(LSTM_SEQUENCE_LENGTH, len(X_scaled) // 10)
    if seq_len < 5:
        seq_len = 5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [INFO] Device: {device}, Sequence length: {seq_len}, Channels: {channels}")

    tscv = TimeSeriesSplit(n_splits=5)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        # Ensure we have enough data for sequences
        if len(train_idx) <= seq_len or len(val_idx) <= seq_len:
            print(f"  Fold {fold+1}: SKIPPED (insufficient data)")
            continue

        # Scale on training data only
        train_scaler = StandardScaler()
        X_train_s = train_scaler.fit_transform(X_raw[train_idx])
        X_val_s = train_scaler.transform(X_raw[val_idx])

        train_dataset = PM25SequenceDataset(X_train_s, y_raw[train_idx], seq_len)
        val_dataset = PM25SequenceDataset(X_val_s, y_raw[val_idx], seq_len)

        if len(train_dataset) == 0 or len(val_dataset) == 0:
            print(f"  Fold {fold+1}: SKIPPED (no sequences)")
            continue

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        # Model
        model = LSTMClassifier(
            input_size=len(channels),
            hidden_size=64,
            num_layers=2,
            dropout=0.3,
        ).to(device)

        # Handle class imbalance with pos_weight
        n_pos = y_raw[train_idx].sum()
        n_neg = len(train_idx) - n_pos
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=5, factor=0.5
        )

        # Training loop
        best_val_loss = float("inf")
        patience_counter = 0
        max_patience = 15
        n_epochs = 100

        for epoch in range(n_epochs):
            model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()

                # Use raw logits for BCEWithLogitsLoss
                logits = model.fc[:-1](model.lstm(X_batch)[0][:, -1, :])
                logits = nn.Linear(32, 1).to(device)(
                    nn.ReLU()(nn.Linear(64, 32).to(device)(model.lstm(X_batch)[0][:, -1, :]))
                ).squeeze(-1)

                # Simpler approach: use BCE with sigmoid output
                output = model(X_batch)
                loss = nn.BCELoss()(output, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    output = model(X_batch)
                    loss = nn.BCELoss()(output, y_batch)
                    val_loss += loss.item()

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= max_patience:
                break

        # Final evaluation
        model.eval()
        all_preds = []
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                probs = model(X_batch).cpu().numpy()
                preds = (probs >= 0.5).astype(int)
                all_probs.extend(probs.tolist())
                all_preds.extend(preds.tolist())
                all_labels.extend(y_batch.numpy().tolist())

        if all_labels:
            metrics = evaluate_metrics(
                np.array(all_labels),
                np.array(all_preds),
                np.array(all_probs),
            )
            fold_metrics.append(metrics)
            print(f"  Fold {fold+1}: F1={metrics['f1']:.4f}, Prec={metrics['precision']:.4f}, "
                  f"Rec={metrics['recall']:.4f}, AUC={metrics['roc_auc']:.4f}")

    if fold_metrics:
        avg = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
        std = {k: np.std([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    else:
        avg = {"f1": 0, "precision": 0, "recall": 0, "roc_auc": 0}
        std = {"f1": 0, "precision": 0, "recall": 0, "roc_auc": 0}

    print(f"\n  [MEAN] F1={avg['f1']:.4f}±{std['f1']:.4f}, "
          f"Prec={avg['precision']:.4f}±{std['precision']:.4f}, "
          f"Rec={avg['recall']:.4f}±{std['recall']:.4f}, "
          f"AUC={avg['roc_auc']:.4f}±{std['roc_auc']:.4f}")

    return {"model_name": "LSTM", "avg": avg, "std": std, "fold_metrics": fold_metrics}


# ============================================================
# Comparison & Reporting
# ============================================================

def print_comparison_table(results: list):
    """Print a formatted comparison table of all models."""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON TABLE")
    print("=" * 80)
    print(f"{'Model':<25} {'F1':>12} {'Precision':>12} {'Recall':>12} {'ROC-AUC':>12}")
    print("-" * 80)

    for r in results:
        avg = r["avg"]
        std = r["std"]
        print(f"{r['model_name']:<25} "
              f"{avg['f1']:.4f}±{std['f1']:.4f} "
              f"{avg['precision']:.4f}±{std['precision']:.4f} "
              f"{avg['recall']:.4f}±{std['recall']:.4f} "
              f"{avg['roc_auc']:.4f}±{std['roc_auc']:.4f}")

    print("=" * 80)


def save_comparison_table(results: list, path: Path = None):
    """Save comparison table as CSV."""
    if path is None:
        path = RESULTS_DIR / "model_comparison.csv"

    rows = []
    for r in results:
        row = {"model": r["model_name"]}
        for metric in ["f1", "precision", "recall", "roc_auc"]:
            row[f"{metric}_mean"] = r["avg"][metric]
            row[f"{metric}_std"] = r["std"][metric]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[SAVE] Comparison table saved to {path}")
    return df


def run_training(features_path: str = None, n_optuna_trials: int = 50):
    """Main training pipeline."""
    if features_path is None:
        features_path = PROCESSED_DIR / "chennai_features.csv"

    print("=" * 60)
    print("PM2.5 SPIKE PREDICTION — MODEL TRAINING")
    print("=" * 60)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load features
    df = pd.read_csv(features_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print(f"[INFO] Loaded {len(df)} records with {len(df.columns)} columns")
    print(f"[INFO] Spike distribution: {df[TARGET_COL].value_counts().to_dict()}")

    # Train all three models
    results = []

    # Model 1: Baseline LightGBM
    result1 = train_baseline_lgbm(df)
    results.append(result1)

    # Model 2: Full LightGBM with Optuna
    result2 = train_full_lgbm(df, n_optuna_trials=n_optuna_trials)
    results.append(result2)

    # Model 3: LSTM
    result3 = train_lstm(df)
    results.append(result3)

    # Comparison
    print_comparison_table(results)
    save_comparison_table(results)

    return results


if __name__ == "__main__":
    results = run_training(n_optuna_trials=50)
