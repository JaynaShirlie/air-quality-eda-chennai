"""
fetch_weather.py — Fetch historical hourly weather data from Open-Meteo for Chennai.

Uses the Open-Meteo Archive API (free, no API key needed):
  https://archive-api.open-meteo.com/v1/archive

Variables fetched:
  temperature_2m, relative_humidity_2m, precipitation,
  wind_speed_10m, wind_direction_10m, cloud_cover

Chunks requests by year to avoid API timeouts.
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path

try:
    import openmeteo_requests
    import requests_cache
    from retry_requests import retry
    HAS_OPENMETEO = True
except ImportError:
    HAS_OPENMETEO = False

# Chennai coordinates
LATITUDE = 13.0827
LONGITUDE = 80.2707
TIMEZONE = "Asia/Kolkata"

# Open-Meteo Historical Archive API
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Weather variables to fetch
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _create_client():
    """Create an Open-Meteo API client with caching and retry."""
    cache_dir = PROJECT_ROOT / ".cache"
    cache_dir.mkdir(exist_ok=True)

    cache_session = requests_cache.CachedSession(
        str(cache_dir / "openmeteo_cache"),
        expire_after=-1,  # Never expire (historical data doesn't change)
    )
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    return openmeteo_requests.Client(session=retry_session)


def fetch_weather_chunk(client, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch one chunk of weather data from Open-Meteo Archive API.

    Args:
        client: openmeteo_requests.Client
        start_date: "YYYY-MM-DD"
        end_date: "YYYY-MM-DD"

    Returns:
        pd.DataFrame with hourly weather data
    """
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": HOURLY_VARIABLES,
        "timezone": TIMEZONE,
    }

    responses = client.weather_api(ARCHIVE_URL, params=params)
    response = responses[0]

    # Extract hourly data
    hourly = response.Hourly()

    # Build datetime index
    hourly_data = {
        "datetime": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        )
    }

    # Extract each variable by index (order matches HOURLY_VARIABLES)
    for i, var_name in enumerate(HOURLY_VARIABLES):
        hourly_data[var_name] = hourly.Variables(i).ValuesAsNumpy()

    df = pd.DataFrame(data=hourly_data)

    # Convert to IST timezone
    df["datetime"] = df["datetime"].dt.tz_convert("Asia/Kolkata")
    df["datetime"] = df["datetime"].dt.tz_localize(None)

    return df


def fetch_weather_fallback(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fallback: Fetch weather data using plain requests if openmeteo-requests
    is not installed.
    """
    import requests

    all_data = []

    # Parse dates and chunk by year
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    current_start = start
    while current_start <= end:
        current_end = min(
            pd.Timestamp(f"{current_start.year}-12-31"),
            end,
        )

        params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "start_date": current_start.strftime("%Y-%m-%d"),
            "end_date": current_end.strftime("%Y-%m-%d"),
            "hourly": ",".join(HOURLY_VARIABLES),
            "timezone": TIMEZONE,
        }

        print(f"  [FETCH] {current_start.strftime('%Y-%m-%d')} to {current_end.strftime('%Y-%m-%d')}")

        resp = requests.get(ARCHIVE_URL, params=params, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        if "hourly" in data:
            chunk_df = pd.DataFrame(data["hourly"])
            chunk_df.rename(columns={"time": "datetime"}, inplace=True)
            chunk_df["datetime"] = pd.to_datetime(chunk_df["datetime"])
            all_data.append(chunk_df)

        current_start = pd.Timestamp(f"{current_start.year + 1}-01-01")
        time.sleep(1)  # Be polite to the API

    if not all_data:
        raise RuntimeError("No weather data fetched from Open-Meteo")

    return pd.concat(all_data, ignore_index=True)


def fetch_chennai_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch historical hourly weather for Chennai over the given date range.

    Chunks requests by year to avoid Open-Meteo API timeouts.

    Args:
        start_date: "YYYY-MM-DD" format
        end_date: "YYYY-MM-DD" format

    Returns:
        pd.DataFrame with columns: datetime + HOURLY_VARIABLES
    """
    print(f"[INFO] Fetching Open-Meteo weather data for Chennai")
    print(f"       Lat={LATITUDE}, Lon={LONGITUDE}")
    print(f"       Range: {start_date} to {end_date}")

    if HAS_OPENMETEO:
        print("[INFO] Using openmeteo-requests library")
        client = _create_client()

        all_chunks = []
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        current_start = start

        while current_start <= end:
            current_end = min(
                pd.Timestamp(f"{current_start.year}-12-31"),
                end,
            )
            chunk_start = current_start.strftime("%Y-%m-%d")
            chunk_end = current_end.strftime("%Y-%m-%d")
            print(f"  [FETCH] {chunk_start} to {chunk_end}")

            chunk_df = fetch_weather_chunk(client, chunk_start, chunk_end)
            all_chunks.append(chunk_df)

            current_start = pd.Timestamp(f"{current_start.year + 1}-01-01")
            time.sleep(0.5)

        df = pd.concat(all_chunks, ignore_index=True)
    else:
        print("[INFO] openmeteo-requests not installed, using requests fallback")
        df = fetch_weather_fallback(start_date, end_date)

    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    print(f"[INFO] Weather data fetched: {len(df)} hourly records")
    print(f"[INFO] Date range: {df['datetime'].min()} to {df['datetime'].max()}")

    # Save raw weather data
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    weather_csv = RAW_DIR / "chennai_weather.csv"
    df.to_csv(weather_csv, index=False)
    print(f"[INFO] Raw weather data saved to {weather_csv}")

    return df


if __name__ == "__main__":
    # Fetch for the Kaggle dataset date range (2015-2020)
    df = fetch_chennai_weather("2015-01-01", "2020-07-01")
    print("\nWeather data head:")
    print(df.head())
    print("\nWeather data describe:")
    print(df.describe())
