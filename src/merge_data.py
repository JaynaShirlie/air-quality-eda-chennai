"""
merge_data.py — Merge Kaggle pollution data with Open-Meteo weather data.

The Kaggle dataset is daily, so we merge on date (not hour).
The weather data is hourly, so we aggregate it to daily stats before merging.

Output: data/processed/chennai_merged.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

from src.data_loader import load_kaggle_data, get_date_range
from src.fetch_weather import fetch_chennai_weather

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def aggregate_weather_to_daily(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate hourly weather data to daily statistics.

    For each day, compute:
      - temperature_2m: daily mean
      - relative_humidity_2m: daily mean
      - precipitation: daily sum
      - wind_speed_10m: daily mean
      - wind_direction_10m: daily mean (circular mean approximation)
      - cloud_cover: daily mean

    Also keep hourly data for feature engineering later by computing
    additional stats (min, max, etc.)
    """
    df = weather_df.copy()
    df["date"] = pd.to_datetime(df["datetime"]).dt.date
    df["date"] = pd.to_datetime(df["date"])

    daily_agg = df.groupby("date").agg(
        temperature_2m_mean=("temperature_2m", "mean"),
        temperature_2m_min=("temperature_2m", "min"),
        temperature_2m_max=("temperature_2m", "max"),
        relative_humidity_2m_mean=("relative_humidity_2m", "mean"),
        relative_humidity_2m_min=("relative_humidity_2m", "min"),
        relative_humidity_2m_max=("relative_humidity_2m", "max"),
        precipitation_sum=("precipitation", "sum"),
        precipitation_max=("precipitation", "max"),
        wind_speed_10m_mean=("wind_speed_10m", "mean"),
        wind_speed_10m_min=("wind_speed_10m", "min"),
        wind_speed_10m_max=("wind_speed_10m", "max"),
        wind_direction_10m_mean=("wind_direction_10m", "mean"),
        cloud_cover_mean=("cloud_cover", "mean"),
        # Count hours with stagnant wind (< 2 m/s)
        stagnant_hours=("wind_speed_10m", lambda x: (x < 2.0).sum()),
        # Count hours with precipitation
        rainy_hours=("precipitation", lambda x: (x > 0).sum()),
    ).reset_index()

    return daily_agg


def merge_pollution_weather(
    pollution_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge daily pollution data with aggregated daily weather data.

    Uses inner join on date to keep only days with both data sources.
    """
    # Aggregate weather to daily
    daily_weather = aggregate_weather_to_daily(weather_df)

    # Ensure both have a common date column
    pollution = pollution_df.copy()
    if isinstance(pollution.index, pd.DatetimeIndex):
        pollution = pollution.reset_index()
        pollution.rename(columns={"Date": "date"}, inplace=True)
    if "Date" in pollution.columns:
        pollution.rename(columns={"Date": "date"}, inplace=True)

    pollution["date"] = pd.to_datetime(pollution["date"]).dt.normalize()
    daily_weather["date"] = pd.to_datetime(daily_weather["date"]).dt.normalize()

    # Inner join
    merged = pd.merge(pollution, daily_weather, on="date", how="inner")

    print(f"[INFO] Pollution records: {len(pollution)}")
    print(f"[INFO] Weather daily records: {len(daily_weather)}")
    print(f"[INFO] Merged records (inner join): {len(merged)}")

    return merged


def run_merge():
    """Main merge pipeline."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Load Kaggle data
    print("=" * 60)
    print("STEP 1: Loading Kaggle Chennai pollution data")
    print("=" * 60)
    pollution_df = load_kaggle_data()

    # Step 2: Determine date range
    start_date, end_date = get_date_range(pollution_df)
    print(f"\n[INFO] Pollution data date range: {start_date} to {end_date}")

    # Step 3: Fetch weather data
    print("\n" + "=" * 60)
    print("STEP 2: Fetching Open-Meteo weather data")
    print("=" * 60)
    weather_df = fetch_chennai_weather(start_date, end_date)

    # Step 4: Merge
    print("\n" + "=" * 60)
    print("STEP 3: Merging pollution + weather data")
    print("=" * 60)
    merged_df = merge_pollution_weather(pollution_df, weather_df)

    # Step 5: Save
    output_path = PROCESSED_DIR / "chennai_merged.csv"
    merged_df.to_csv(output_path, index=False)
    print(f"\n[INFO] Merged dataset saved to {output_path}")
    print(f"[INFO] Shape: {merged_df.shape}")
    print(f"[INFO] Columns: {list(merged_df.columns)}")

    return merged_df


if __name__ == "__main__":
    merged = run_merge()
    print("\n" + "=" * 60)
    print("MERGE COMPLETE")
    print("=" * 60)
    print(merged.head())
    print(merged.describe())
