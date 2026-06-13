"""
data_loader.py — Load and clean the Kaggle Air Quality dataset for Chennai.

Handles:
  - Downloading via kaggle CLI (if configured)
  - Filtering for City == "Chennai"
  - Parsing datetime, forward-filling short gaps, dropping large gaps
"""

import os
import subprocess
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path

# Project root is two levels up from this file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

KAGGLE_DATASET = "rohanrao/air-quality-data-in-india"
EXPECTED_CSV = "city_day.csv"  # Main file in the Kaggle dataset


def download_kaggle_data() -> Path:
    """
    Attempt to download the Kaggle dataset using the kaggle CLI.
    Returns the path to the extracted CSV.
    Falls back to manual-download instructions if CLI is not configured.
    """
    csv_path = RAW_DIR / EXPECTED_CSV
    if csv_path.exists():
        print(f"[INFO] Kaggle CSV already exists at {csv_path}")
        return csv_path

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    try:
        print("[INFO] Attempting Kaggle CLI download...")
        subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", KAGGLE_DATASET,
                "-p", str(RAW_DIR),
                "--unzip",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"[INFO] Kaggle dataset downloaded and extracted to {RAW_DIR}")

        # The dataset may contain multiple CSVs; we want city_day.csv
        if csv_path.exists():
            return csv_path

        # Try to find it in any subdirectory
        for f in RAW_DIR.rglob(EXPECTED_CSV):
            return f

        raise FileNotFoundError(f"{EXPECTED_CSV} not found after extraction")

    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"[WARNING] Kaggle CLI download failed: {e}")
        print()
        print("=" * 70)
        print("MANUAL DOWNLOAD INSTRUCTIONS:")
        print("=" * 70)
        print(f"1. Go to: https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
        print(f"2. Download the dataset ZIP file")
        print(f"3. Extract '{EXPECTED_CSV}' to: {RAW_DIR}")
        print("=" * 70)
        print()
        raise FileNotFoundError(
            f"Please download '{EXPECTED_CSV}' manually to {RAW_DIR}"
        )


def load_kaggle_data(csv_path: Path = None) -> pd.DataFrame:
    """
    Load and clean the Kaggle Air Quality CSV for Chennai.

    Steps:
      1. Load CSV, filter City == "Chennai"
      2. Parse Date column to datetime
      3. Sort by date
      4. Forward-fill gaps ≤ 3 hours (daily data: treat as ≤ 3 days)
      5. Drop rows with remaining NaN in PM2.5

    Returns:
        pd.DataFrame with DatetimeIndex and cleaned pollutant columns.
    """
    if csv_path is None:
        csv_path = RAW_DIR / EXPECTED_CSV

    if not csv_path.exists():
        csv_path = download_kaggle_data()

    print(f"[INFO] Loading Kaggle data from {csv_path}")
    df = pd.read_csv(csv_path)

    # --- Filter for Chennai ---
    print(f"[INFO] Total rows in dataset: {len(df)}")
    df = df[df["City"] == "Chennai"].copy()
    print(f"[INFO] Chennai rows: {len(df)}")

    if df.empty:
        raise ValueError("No Chennai data found in the dataset!")

    # --- Parse datetime ---
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=False)
    df = df.sort_values("Date").reset_index(drop=True)

    # --- Handle PM2.5 specifically ---
    # The Kaggle dataset has daily data with columns like PM2.5, PM10, NO, NO2, etc.
    # We focus on PM2.5 as our target variable
    if "PM2.5" not in df.columns:
        raise ValueError("PM2.5 column not found in dataset!")

    # --- Forward-fill small gaps ---
    # Since this is daily data, forward-fill gaps of up to 3 days
    df = df.set_index("Date")

    # Resample to daily frequency to make gaps explicit
    df = df.resample("D").first()

    # Forward fill for gaps up to 3 days
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].ffill(limit=3)

    # --- Drop rows where PM2.5 is still NaN (larger gaps) ---
    before_drop = len(df)
    df = df.dropna(subset=["PM2.5"])
    after_drop = len(df)
    print(f"[INFO] Dropped {before_drop - after_drop} rows with missing PM2.5")
    print(f"[INFO] Final Chennai dataset: {len(df)} days")
    print(f"[INFO] Date range: {df.index.min()} to {df.index.max()}")

    return df


def get_date_range(df: pd.DataFrame) -> tuple:
    """Extract the start and end dates from the loaded DataFrame."""
    return df.index.min().strftime("%Y-%m-%d"), df.index.max().strftime("%Y-%m-%d")


if __name__ == "__main__":
    df = load_kaggle_data()
    print("\nDataset head:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())
    print("\nPM2.5 statistics:")
    print(df["PM2.5"].describe())
