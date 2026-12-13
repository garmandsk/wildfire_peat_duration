# Wildfire & Tropical Peatland Fire Duration Prediction (`wildfire_peat_duration`)

End-to-end multimodal Earth observation and hybrid machine learning pipeline for predicting **continuous wildfire containment duration (in days)** across mineral soils and tropical peatland ecosystems in Central Kalimantan, Indonesia (2018–2024).

See [DATASET.md](./DATASET.md) for dataset sources, counts, distributions, folder structure, and annotation details.

## Architecture Overview

To capture surface fire dynamics, persistent subsurface peat smoldering, natural/canal firebreaks, and heavy-tailed duration distributions without underestimation bias, the pipeline integrates four modular stages:

1. **Stage 0 — Multi-Sensor Data Curation & Spatio-Temporal Clustering:**
   - Aligns historical fire records (SIPONGI KLHK / BNPB) and national Peat Hydrological Unit (KHG) & peat depth maps (KLHK / BBSDLP) with NASA FIRMS active fire detections (VIIRS 375 m & MODIS 1 km, confidence ≥ 90%).
   - Reconstructs fire events via spatio-temporal DBSCAN clustering (5 km Haversine radius, 7-day window, 3-day smoldering interruption tolerance).
   - Extracts multi-sensor features from Google Earth Engine: cloud-free Sentinel-2/Landsat-8/9 `SWIR–NIR–Red` composites (30 × 30 km), Nighttime TIR LST anomalies, ECMWF ERA5-Land meteorology & soil moisture (`swvl1–swvl3`), NASA SMAP L-Band, Sentinel-1 C-Band SAR (`VV/VH`), Sentinel-5P TROPOMI CO, and ALOS World 3D DEM.
2. **Stage 1 — Training-Free Spatial Segmentation (`SegEarth-OV3 / SAM 3`):**
   - Uses frozen `Perception Encoder-Large+` with Dual-Head Mask Fusion and Presence-Guided Filtering to extract tropical fuel maps, burn scars, natural firebreaks, and peatland canal networks.
   - Discretizes each 30 × 30 km scene into a regular $10 \times 10$ spatial grid (3 × 3 km per cell) with dual-mode cumulative state updates (active hotspots + nighttime thermal anomalies).
3. **Stage 2 — Spatio-Temporal Evolution Modeling (`ST-Transformer`):**
   - Processes grid time-series tensors using Decoupled Embeddings ($\text{Emb}_T \oplus \text{Emb}_S \oplus \text{Emb}_V$) and Sparse Multi-Head Self-Attention (80th-percentile threshold) to capture fire spread rates and persistent peat smoldering without over-smoothing.
4. **Stage 3 — Feature Selection & Regression (`Weighted Asymmetric XGBoost`):**
   - Filters multimodal tabular and latent features via Sequential Genetic Algorithm (GA) constrained by $\text{VIF} \le 10$.
   - Trains a log-transformed regressor ($y = \log(1 + D)$) with bounded KDE inverse-density sample weights $[1, 10]$ and an Asymmetric Custom Objective Loss ($\alpha_{\text{under}} \in [3, 5]$) to penalize underestimation on long-duration peatland megafires.

## Validation Protocol

Strict chronological **Temporal Split** to prevent data leakage:
- **Train & Cross-Validation Set:** January 1, 2018 – December 31, 2022
- **Hold-Out Test Set:** January 1, 2023 – December 31, 2024 (including the 2023 El Niño dry season)

## Locked Tech Stack

- **Geospatial & Data Engineering:** Python 3.12.11, Google Earth Engine API, QGIS 3.44.15, GeoPandas, Shapely, Xarray, SciPy
- **Computer Vision & Deep Learning:** PyTorch 2.1.x (CUDA 12.1), Hugging Face Transformers, SegEarth-OV3 (SAM 3)
- **Tabular ML & MLOps:** XGBoost 2.0.x, Scikit-Learn, Statsmodels, PyGAD/DEAP, Optuna, MLflow, DagsHub
