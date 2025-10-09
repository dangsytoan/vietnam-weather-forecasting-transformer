# 🌤️ Multivariate Time-Series Weather Forecasting Pipeline (Vietnam)

[![Open Final Notebook In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dangsytoan/vietnam-weather-forecasting-transformer/blob/main/notebooks/04_multicity_transformer_lstm_loco_shap.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras-FF6F00?logo=tensorflow&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP-purple)

An end-to-end **multi-city, multivariate 24-hour weather forecasting pipeline** predicting hourly **Temperature (`temperature_2m`)** and **Relative Humidity (`relative_humidity_2m`)** across **8 Vietnamese cities** (2019–2025) using a hybrid **Transformer Encoder + LSTM Decoder** architecture, **Leave-One-City-Out (LOCO)** domain generalization evaluation, and **SHAP** explainability.

> *Graduation Internship Research Project — VNU University of Engineering and Technology (VNU-UET), Oct 2025.*

📄 **[Read Full Technical Report (Vietnamese PDF)](docs/Technical_Report_Vietnam_Weather_Forecasting.pdf)**

---

## 🏗️ System Pipeline & Key Highlights

1. **Automated 24/7 Data Collection Pipeline (`Open-Meteo REST API`)**
   - Retrieves hourly meteorological data (2019–2025) across 8 diverse cities (plains, coastal, highlands): *Ha Noi, Hai Phong, Da Nang, Hue, Nha Trang, Da Lat, Ho Chi Minh City, Can Tho*.
   - Implements yearly/city batching, delay injection, retry logic, and local CSV caching (`{city}_{year}.csv`) to reliably process millions of hourly records without hitting API rate limits (`HTTP 429`).
2. **Preprocessing & Spatio-Temporal Feature Engineering**
   - UTC → `Asia/Ho_Chi_Minh` timezone standardization, `DatetimeIndex` alignment, and time-based interpolation.
   - **9 Dynamic Features:** `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `wind_speed_10m`, `wind_direction_10m`, `pressure_msl`, `surface_pressure`, `cloud_cover`, `precipitation`.
   - **8 Static Spatial Features** (broadcast across the 24h window): `lat`, `lon`, `elevation`, `coastal`, `lat_rad_sin`, `lat_rad_cos`, `lon_rad_sin`, `lon_rad_cos`.
   - Separate normalization scalers (dynamic / static / target) fit strictly on training cities to prevent data leakage under LOCO.
3. **Hybrid Deep Learning Architecture (`24h → 24h`)**
   - **Encoder:** Multi-Head Self-Attention (`MHA`) + Feed-Forward Network (`FFN`) + `LayerNorm` + Sinusoidal Positional Encoding (`float32`).
   - **Decoder:** `GlobalAveragePooling1D` → `RepeatVector(24)` → `LSTM` → `TimeDistributed(Dense(2))`.
   - **Weighted Loss:** `0.7 × MSE(Temp) + 0.3 × MSE(RH)` with Adam optimizer and Early Stopping.
4. **Domain Generalization (LOCO) & Explainable AI (SHAP)**
   - **Leave-One-City-Out (LOCO):** Holds out an entire unseen city for testing in each fold.
   - **SHAP Analysis:** Quantifies both feature importance and temporal lag contributions (`Temp @ h+1`, `Temp @ mean24`, `RH @ h+1`, `RH @ mean24`), confirming physically consistent attention to temperature, sea-level pressure, dew point, and recent time steps.

---

## 📊 Quantitative Results (LOCO — 24h Average)

Compared to the single-step CNN-LSTM baseline (`Temp RMSE ≈ 0.5560°C`), the multi-city Transformer + LSTM model achieves strong zero-shot domain generalization across unseen plain and coastal cities (**0.21–0.33°C**):

| Held-Out Test City | Temp RMSE (°C) | RH RMSE (%) | Temp MAE (°C) | RH MAE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Da Nang** | 0.2109 | 0.3993 | 0.1555 | 0.3006 |
| **Can Tho** | 0.2300 | 0.4168 | 0.1677 | 0.3045 |
| **Ho Chi Minh City** | 0.2379 | 0.4629 | 0.1735 | 0.3351 |
| **Hue** | 0.2725 | 0.4618 | 0.2108 | 0.3557 |
| **Nha Trang** | 0.2785 | 0.5161 | 0.2245 | 0.4114 |
| **Hai Phong** | 0.2978 | 0.5803 | 0.2235 | 0.4329 |
| **Ha Noi** | 0.3250 | 0.6107 | 0.2495 | 0.4552 |
| **Da Lat** *(Highland)* | 1.7656 | 1.2264 | 1.6290 | 0.9471 |
| **8-City Average** | **0.4523** | **0.5843** | **0.3792** | **0.4428** |

---

## 📈 Horizon Error Curves & SHAP Explainability

| Temperature RMSE by Horizon (LOCO) | Relative Humidity RMSE by Horizon (LOCO) |
| :---: | :---: |
| ![Temp RMSE by Horizon](figures/temp_rmse_by_horizon.png) | ![RH RMSE by Horizon](figures/rh_rmse_by_horizon.png) |

| SHAP Feature Importance (`Temp @ h+1`) | SHAP Temporal Heatmap (`Temp @ mean24`) |
| :---: | :---: |
| ![SHAP Feature Importance](figures/shap_feature_importance_temp_h1.png) | ![SHAP Temporal Heatmap](figures/shap_heatmap_temp_mean24.png) |

---

## 📁 Repository Structure & Experiment Progression

```text
vietnam-weather-forecasting-transformer/
├── notebooks/
│   ├── 01_feature_selection_cnn_lstm.ipynb          # Feature selection & atmospheric input study (CNN-LSTM)
│   ├── 02_hybrid_gfs_residual_cnn_lstm.ipynb        # Hybrid NWP (GFS) + CNN-LSTM residual correction experiment
│   ├── 03_multistep_transformer_single_city.ipynb   # Multi-step 24h Transformer prototyping
│   └── 04_multicity_transformer_lstm_loco_shap.ipynb # Final 8-city pipeline: Transformer+LSTM, LOCO & SHAP
├── figures/                                         # Exported LOCO horizon curves & SHAP plots
├── docs/                                            # Full technical report (PDF)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

1. Click the **Open in Colab** badge at the top of this README (recommended: `Runtime → Change runtime type → T4 GPU`).
2. Or run locally:
```bash
pip install -r requirements.txt
jupyter notebook notebooks/04_multicity_transformer_lstm_loco_shap.ipynb
```
