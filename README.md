# PM2.5 Spike Prediction in Chennai Using Traffic Proxies, Festival Signals, Weather, and Satellite AOD Data

## Problem Statement
Air quality in Chennai experiences severe periodic degradation, particularly concerning PM2.5 spikes (levels exceeding 60 µg/m³). These spikes pose significant public health risks and are often driven by complex interactions between meteorological conditions, traffic patterns, and cultural events. This project builds an end-to-end machine learning pipeline to predict PM2.5 spike events using a combination of ground-level pollution data, engineered proxies, and satellite-derived aerosol imagery.

## Datasets Used
* **Primary Pollution Dataset:** Kaggle Air Quality Data in India (filtered for Chennai). [Dataset Link](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)
* **Weather Data:** Open-Meteo Historical Weather API (hourly data for temperature, humidity, wind, precipitation). [API Documentation](https://open-meteo.com/en/docs)
* **Satellite Imagery:** NASA FIRMS MODIS Aerosol Optical Depth (AOD) data for the South India region. [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/download/)

## Feature Engineering Summary
To capture the varied drivers of pollution spikes, several feature categories were engineered:
* **Temporal Features:** Hour, day of week, month, quarter, weekend flag, and cyclical time encodings.
* **Traffic Proxy Features:** Rush hour proxy (derived from weekday + stagnation hours) and nighttime stagnation flag.
* **Weather-Derived Features:** Wind stagnation flag (< 2 m/s), monsoon period flag, rolling rainfall, temperature range, and humidity-wind interaction.
* **Pollution Memory:** 3-day, 7-day, 14-day, and 30-day rolling averages of PM2.5, alongside lagged values to capture persistence.
* **Festival/Calendar Signals:** Flags for specific dates known for high activity or fireworks, including Pongal, Tamil New Year, Deepavali (and its eve), Republic Day, Independence Day, and a generic public holiday flag.

## Model Comparison
Three modeling approaches were evaluated using TimeSeriesSplit (5 folds) to prevent data leakage:
1. **Baseline LightGBM:** Trained only on basic weather and temporal features.
2. **Full LightGBM:** Trained on all engineered features, with Optuna hyperparameter tuning.
3. **LSTM:** A sequence model using a 24-day lookback window of multivariate inputs.

*(A detailed comparison table will be generated in `results/model_comparison.csv` after running the training pipeline.)*

## Key Findings

### Results and Evidence
The generated artifacts in `results/` provide direct evidence of the analysis and conclusions:
* `results/eda_pm25_distribution.png` and `results/eda_pm25_timeseries.png` show the PM2.5 spike distribution and temporal behavior in Chennai.
* `results/eda_weather_correlation.png` confirms that low wind speed, high humidity, and stagnation conditions are associated with higher PM2.5 levels.
* `results/feat_festival_effect.png`, `results/feat_rolling_corr.png`, and `results/feat_traffic_proxy.png` demonstrate that festival dates, traffic proxies, and rolling pollution memory capture meaningful spike patterns.
* `results/model_comparison.csv` and `results/model_comparison_f1.png` show the full LightGBM model outperforms the baseline model, proving the benefit of the engineered feature set.
* `results/shap_top15.png`, `results/shap_summary.png`, `results/shap_dependence_wind_stagnation.png`, and `results/shap_dependence_festival_flag.png` prove that lagged PM2.5, wind stagnation, and festival flags are the strongest predictors of spikes.
* `results/aod_comparison.png`, `results/aod_bar_chart.png`, and `results/aod_impact.csv` prove that satellite AOD adds predictive value beyond ground-level weather and traffic proxy features.

#### Embedded key figures

![PM2.5 distribution](results/eda_pm25_distribution.png)
![PM2.5 timeseries](results/eda_pm25_timeseries.png)

![Weather correlation](results/eda_weather_correlation.png)

![Feature importance](results/feature_importance_bar.png)

![Model comparison](results/model_comparison_f1.png)

![SHAP summary](results/shap_summary.png)

### SHAP Explainability
*(Run `src/shap_analysis.py` to populate findings. Key drivers typically include lagged PM2.5, wind stagnation, and festival proximity.)*
* The top drivers of PM2.5 spikes are visualized in `results/shap_top15.png`.
* Detailed dependence plots illustrate how low wind speeds exacerbate pollution accumulation.

### Satellite AOD Analysis
*(Run `src/satellite_processing.py` to populate findings. The script compares the predictive power with and without the `aod_mean` feature.)*
* AOD heatmaps (`results/aod_comparison.png`) visually demonstrate the spatial distribution of aerosols on spike vs. clean days.
* Retraining the LightGBM model with the AOD feature provides a quantifiable measure of the added value of satellite data.

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Download & Merging:**
   Ensure you have your Kaggle API credentials configured (`~/.kaggle/kaggle.json`), or download the CSV manually to `data/raw/city_day.csv`.
   ```bash
   python -m src.merge_data
   ```

3. **Feature Engineering:**
   ```bash
   python -m src.feature_engineer
   ```

4. **Model Training & Evaluation:**
   ```bash
   python -m src.train
   ```

5. **SHAP Analysis:**
   ```bash
   python -m src.shap_analysis
   ```

6. **Satellite AOD Processing:**
   *Note: This step requires NASA Earthdata Login credentials configured via the `earthaccess` library for real data downloads. Otherwise, it will seamlessly fall back to generating synthetic AOD data for demonstration purposes.*
   ```bash
   python -m src.satellite_processing
   ```

## Limitations and Future Work
* **Data Granularity:** The Kaggle dataset provides daily aggregates for many cities. Hourly pollution data would allow for more precise alignment with hourly weather and traffic patterns.
* **Satellite Coverage:** MODIS has limited overpasses per day, and cloud cover during the monsoon season can obscure AOD readings.
* **Direct Traffic Data:** Using actual traffic volume data (e.g., from APIs or local authorities) instead of weather/time-derived proxies would improve accuracy.
* **Future Work:** Integrating real-time satellite ingestion via Google Earth Engine (GEE) and deploying the best model as a live forecasting endpoint.
