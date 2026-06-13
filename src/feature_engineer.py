"""
feature_engineer.py — Engineer all features for PM2.5 spike prediction.

Features engineered:
  1. Temporal: hour, day_of_week, month, quarter, is_weekend
  2. Traffic proxy: is_rush_hour, is_night
  3. Weather-derived: wind_stagnation, monsoon_flag, rolling/lag features
  4. Festival/calendar: festival_flag, days_to_nearest_festival, public_holiday
  5. Target: pm25_spike (PM2.5 > 60)

Note: Since Kaggle data is daily, "hour"-based features (rush hour, night)
are computed from weather hourly data fractions instead. The rolling/lag
features operate on daily granularity.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date, timedelta

try:
    import holidays
    HAS_HOLIDAYS = True
except ImportError:
    HAS_HOLIDAYS = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ============================================================
# Tamil Nadu Festival Dates (2015–2020)
# ============================================================

FESTIVAL_DATES = {
    # Pongal: January 14-15 every year
    "Pongal": [
        (date(y, 1, 14), date(y, 1, 15))
        for y in range(2015, 2021)
    ],
    # Tamil New Year: April 14 every year
    "Tamil New Year": [
        (date(y, 4, 14), date(y, 4, 14))
        for y in range(2015, 2021)
    ],
    # Deepavali (approximate dates — varies by year)
    "Deepavali": [
        (date(2015, 11, 11), date(2015, 11, 11)),
        (date(2016, 10, 30), date(2016, 10, 30)),
        (date(2017, 10, 19), date(2017, 10, 19)),
        (date(2018, 11, 7), date(2018, 11, 7)),
        (date(2019, 10, 27), date(2019, 10, 27)),
        (date(2020, 11, 14), date(2020, 11, 14)),
    ],
    # Diwali eve (day before Deepavali — fireworks spike)
    "Diwali Eve": [
        (date(2015, 11, 10), date(2015, 11, 10)),
        (date(2016, 10, 29), date(2016, 10, 29)),
        (date(2017, 10, 18), date(2017, 10, 18)),
        (date(2018, 11, 6), date(2018, 11, 6)),
        (date(2019, 10, 26), date(2019, 10, 26)),
        (date(2020, 11, 13), date(2020, 11, 13)),
    ],
    # Chennai Flood anniversary period: November 1-30
    "Chennai Flood Period": [
        (date(y, 11, 1), date(y, 11, 30))
        for y in range(2015, 2021)
    ],
    # Republic Day: January 26
    "Republic Day": [
        (date(y, 1, 26), date(y, 1, 26))
        for y in range(2015, 2021)
    ],
    # Independence Day: August 15
    "Independence Day": [
        (date(y, 8, 15), date(y, 8, 15))
        for y in range(2015, 2021)
    ],
}


def _get_all_festival_dates() -> set:
    """Expand all festival date ranges into a set of individual dates."""
    all_dates = set()
    for festival_name, date_ranges in FESTIVAL_DATES.items():
        for start, end in date_ranges:
            current = start
            while current <= end:
                all_dates.add(current)
                current += timedelta(days=1)
    return all_dates


def _get_festival_dates_list() -> list:
    """Get sorted list of all festival dates for distance calculation."""
    return sorted(_get_all_festival_dates())


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal features based on the date column."""
    df = df.copy()
    dt = pd.to_datetime(df["date"])

    df["day_of_week"] = dt.dt.dayofweek  # 0=Monday
    df["month"] = dt.dt.month
    df["quarter"] = dt.dt.quarter
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    df["day_of_year"] = dt.dt.dayofyear

    # Since we have daily data, we don't have hour-level granularity
    # We add a cyclical encoding for day_of_week and month
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def add_traffic_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add traffic proxy features.

    Since we have daily data, we use weather-derived proxies:
      - stagnant_hours (already from merge): how many hours had wind < 2 m/s
      - is_weekday_high_traffic: weekday with high stagnation
    """
    df = df.copy()

    # Use stagnant_hours from the merged weather data as a traffic proxy
    if "stagnant_hours" in df.columns:
        df["is_rush_hour_proxy"] = (
            (~df["is_weekend"].astype(bool)) &
            (df["stagnant_hours"] > 6)
        ).astype(int)
    else:
        df["is_rush_hour_proxy"] = (~df["is_weekend"].astype(bool)).astype(int)

    # Night proxy: days with very low wind speed on average suggest nighttime stagnation
    if "wind_speed_10m_min" in df.columns:
        df["is_night_stagnation"] = (df["wind_speed_10m_min"] < 1.5).astype(int)
    else:
        df["is_night_stagnation"] = 0

    return df


def add_weather_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add weather-derived features including rolling and lag PM2.5."""
    df = df.copy()

    # Wind stagnation (daily mean wind speed < 2 m/s)
    if "wind_speed_10m_mean" in df.columns:
        df["wind_stagnation"] = (df["wind_speed_10m_mean"] < 2.0).astype(int)
    elif "wind_speed_10m" in df.columns:
        df["wind_stagnation"] = (df["wind_speed_10m"] < 2.0).astype(int)
    else:
        df["wind_stagnation"] = 0

    # Monsoon flag (June-November)
    df["monsoon_flag"] = df["month"].isin([6, 7, 8, 9, 10, 11]).astype(int)

    # Rolling rainfall (use precipitation_sum if available)
    precip_col = "precipitation_sum" if "precipitation_sum" in df.columns else "precipitation"
    if precip_col in df.columns:
        df["rolling_rainfall_7d"] = df[precip_col].rolling(window=7, min_periods=1).sum()
        df["rolling_rainfall_3d"] = df[precip_col].rolling(window=3, min_periods=1).sum()
    else:
        df["rolling_rainfall_7d"] = 0
        df["rolling_rainfall_3d"] = 0

    # Rolling PM2.5 means (daily equivalents of 6h, 12h, 24h → 1d, 2d, 3d, 7d)
    if "PM2.5" in df.columns:
        df["rolling_pm25_3d"] = df["PM2.5"].rolling(window=3, min_periods=1).mean()
        df["rolling_pm25_7d"] = df["PM2.5"].rolling(window=7, min_periods=1).mean()
        df["rolling_pm25_14d"] = df["PM2.5"].rolling(window=14, min_periods=1).mean()
        df["rolling_pm25_30d"] = df["PM2.5"].rolling(window=30, min_periods=1).mean()

        # Lag PM2.5 values (1-day, 2-day, 3-day, 7-day, 14-day)
        df["lag_pm25_1d"] = df["PM2.5"].shift(1)
        df["lag_pm25_2d"] = df["PM2.5"].shift(2)
        df["lag_pm25_3d"] = df["PM2.5"].shift(3)
        df["lag_pm25_7d"] = df["PM2.5"].shift(7)
        df["lag_pm25_14d"] = df["PM2.5"].shift(14)

        # PM2.5 rate of change
        df["pm25_diff_1d"] = df["PM2.5"].diff(1)
        df["pm25_diff_3d"] = df["PM2.5"].diff(3)

    # Temperature range (daily)
    if "temperature_2m_max" in df.columns and "temperature_2m_min" in df.columns:
        df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]

    # Humidity-wind interaction
    if "relative_humidity_2m_mean" in df.columns and "wind_speed_10m_mean" in df.columns:
        df["humidity_wind_interaction"] = (
            df["relative_humidity_2m_mean"] / (df["wind_speed_10m_mean"] + 0.1)
        )

    return df


def add_festival_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add festival and calendar features."""
    df = df.copy()

    # Get all festival dates
    festival_dates_set = _get_all_festival_dates()
    festival_dates_list = _get_festival_dates_list()

    # Festival flag
    df["festival_flag"] = df["date"].apply(
        lambda x: 1 if x.date() in festival_dates_set else 0
    )

    # Days to nearest festival
    def days_to_nearest(dt):
        d = dt.date()
        if not festival_dates_list:
            return 999
        # Binary search for nearest festival date
        min_dist = float("inf")
        for fd in festival_dates_list:
            dist = abs((fd - d).days)
            if dist < min_dist:
                min_dist = dist
            if dist == 0:
                break
        return min_dist

    df["days_to_nearest_festival"] = df["date"].apply(days_to_nearest)

    # Near-festival flag (within 3 days)
    df["near_festival"] = (df["days_to_nearest_festival"] <= 3).astype(int)

    # Deepavali-specific window (known major PM2.5 spike period)
    deepavali_dates = set()
    for start, end in FESTIVAL_DATES["Deepavali"]:
        for delta in range(-2, 3):  # 2 days before to 2 days after
            deepavali_dates.add(start + timedelta(days=delta))
    for start, end in FESTIVAL_DATES["Diwali Eve"]:
        deepavali_dates.add(start)

    df["deepavali_window"] = df["date"].apply(
        lambda x: 1 if x.date() in deepavali_dates else 0
    )

    # Public holidays using holidays library
    if HAS_HOLIDAYS:
        tn_holidays = holidays.India(state="TN", years=range(2015, 2021))
        df["public_holiday"] = df["date"].apply(
            lambda x: 1 if x.date() in tn_holidays else 0
        )
    else:
        print("[WARNING] holidays library not installed — skipping public_holiday feature")
        df["public_holiday"] = 0

    return df


def add_target_variable(df: pd.DataFrame, threshold: float = 60.0) -> pd.DataFrame:
    """Add binary target: pm25_spike = 1 if PM2.5 > threshold."""
    df = df.copy()
    df["pm25_spike"] = (df["PM2.5"] > threshold).astype(int)

    spike_count = df["pm25_spike"].sum()
    total = len(df)
    print(f"[INFO] PM2.5 spike threshold: {threshold} µg/m³")
    print(f"[INFO] Spike events: {spike_count}/{total} ({100*spike_count/total:.1f}%)")

    return df


def engineer_features(input_path: str = None, output_path: str = None) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Reads from data/processed/chennai_merged.csv
    Saves to data/processed/chennai_features.csv
    """
    if input_path is None:
        input_path = PROCESSED_DIR / "chennai_merged.csv"
    if output_path is None:
        output_path = PROCESSED_DIR / "chennai_features.csv"

    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Load merged data
    df = pd.read_csv(input_path)
    df["date"] = pd.to_datetime(df["date"])
    print(f"[INFO] Loaded {len(df)} records from {input_path}")

    # 1. Temporal features
    print("\n[STEP 1] Adding temporal features...")
    df = add_temporal_features(df)

    # 2. Traffic proxy features
    print("[STEP 2] Adding traffic proxy features...")
    df = add_traffic_proxy_features(df)

    # 3. Weather-derived features
    print("[STEP 3] Adding weather-derived features...")
    df = add_weather_derived_features(df)

    # 4. Festival/calendar features
    print("[STEP 4] Adding festival/calendar features...")
    df = add_festival_features(df)

    # 5. Target variable
    print("[STEP 5] Adding target variable (pm25_spike)...")
    df = add_target_variable(df)

    # 6. Fill NaNs (mostly from lag/rolling or missing weather)
    before = len(df)
    df = df.dropna(subset=["PM2.5", "pm25_spike"])
    df = df.fillna(method="ffill").fillna(method="bfill").fillna(0)
    after = len(df)
    print(f"\n[INFO] Dropped {before - after} rows with missing target PM2.5")
    print(f"[INFO] Final feature dataset: {after} records")

    # Save
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Features saved to {output_path}")

    # Summary
    print(f"\n[INFO] Total features: {len(df.columns)}")
    print(f"[INFO] Feature columns:")
    for col in sorted(df.columns):
        print(f"       - {col}")

    return df


if __name__ == "__main__":
    df = engineer_features()
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)
    print(df.head())
    print(df.describe())
