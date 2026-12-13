"""
Prototipe Aplikasi Demo Lokal: Sistem Peringatan Dini & Prediksi Durasi Karhutla Gambut
Arsitektur Hibrida: SegEarth-OV3 (SAM 3), ST-Transformer, & Weighted Asymmetric XGBoost
Wilayah Studi: Kalimantan Tengah (2018-2024)

Cara menjalankan di lokal:
    streamlit run app.py
"""

import json
import pickle
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import joblib
except ImportError:
    joblib = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA DOMAIN
# ==============================================================================
st.set_page_config(
    page_title="Demo Prediksi Durasi Karhutla Gambut",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

N_CLASSES = 6
CLASS_NAMES = [
    "Api Aktif",
    "Burn Scar",
    "Hutan",
    "Semak",
    "Kanal/Sungai",
    "Awan/No-Data/Laut",
]
CLASS_COLORS = [
    "#ff0000",  # 0: Merah (Api Aktif)
    "#8b4513",  # 1: Cokelat (Burn Scar)
    "#1b7837",  # 2: Hijau Tua (Hutan)
    "#a6dba0",  # 3: Hijau Muda (Semak)
    "#2166ac",  # 4: Biru (Kanal / Sungai Darat)
    "#bdbdbd",  # 5: Abu-abu (Awan / No-Data / Laut)
]


# ==============================================================================
# AUTO-DETECT DIREKTORI PROYEK & ARTEFAK LOKAL
# ==============================================================================
def detect_project_paths(custom_dir: str = ""):
    candidates = []
    if custom_dir.strip():
        candidates.append(Path(custom_dir.strip()))

    cwd = Path.cwd()
    candidates.extend(
        [
            cwd,
            cwd.parent,
            Path(r"c:\Users\ASUS\Ilmu\Pembelajaran\Proyek\wildfire_peat_duration"),
            Path.home() / "wildfire_peat_duration",
        ]
    )

    for base in candidates:
        art = base / "artifacts"
        if art.exists() and art.is_dir():
            return base, art
        if base.name == "artifacts" and base.exists():
            return base.parent, base

    return cwd, cwd / "artifacts"


def classify_operational_risk(pred_days: float, is_peatland: int):
    if pred_days >= 30.0:
        return (
            "KRITIS — MEGAFIRE / SMOLDERING KRONIS (≥ 30 Hari)",
            "#b71c1c",
            "Aktivasi Satgas Gabungan penuh, operasi water bombing berkelanjutan, "
            "pembasahan gambut intensif (rewetting & sekat kanal darurat), dan posko logistik jangka panjang.",
        )
    elif pred_days >= 7.0 or (pred_days >= 3.0 and is_peatland == 1):
        return (
            "TINGGI — BARA BAWAH PERMUKAAN AKTIF (3 – 29 Hari)",
            "#e65100",
            "Pengerahan regu pemadam darat berlapis, pemompaan air sumur bor/kanal, "
            "dan pemantauan termal malam + gas CO TROPOMI harian untuk mencegah penjalaran bawah tanah.",
        )
    elif pred_days >= 1.5:
        return (
            "SEDANG — API PERMUKAAN & TRANSISI (1.5 – 3 Hari)",
            "#f9a825",
            "Pemadaman langsung perimeter api aktif, pembuatan sekat bakar mekanis, "
            "serta patroli mopping-up 48 jam pasca-padam.",
        )
    else:
        return (
            "RENDAH — API PERMUKAAN SINGKAT (< 1.5 Hari)",
            "#2e7d32",
            "Respons cepat regu patroli terdekat dan pendinginan titik panas permukaan.",
        )


def create_builtin_demo_dataset() -> pd.DataFrame:
    """Dataset sampel terkalibrasi (mencakup 4 kuadran skenario lapangan) jika folder artifacts lokal belum tersedia."""
    rows = [
        {
            "event_id": "KTG_2019_00607",
            "year": 2019,
            "split": "test",
            "centroid_lat": -1.842,
            "centroid_lon": 113.615,
            "is_peatland": 0,
            "peat_depth_class": 0,
            "peatland_ratio": 0.04,
            "hotspot_count": 6,
            "max_frp": 38.4,
            "mean_frp": 19.2,
            "swvl1": 0.31,
            "swvl3": 0.36,
            "tropomi_co": 0.029,
            "lst_night_anom": 1.2,
            "canal_dist_km": 4.8,
            "burn_scar_ratio": 0.05,
            "forest_ratio": 0.28,
            "shrub_ratio": 0.52,
            "duration_days": 0.50,
            "scenario_tag": "Kuadran 1: Singkat + Tanah Mineral",
        },
        {
            "event_id": "KTG_2019_00619",
            "year": 2019,
            "split": "test",
            "centroid_lat": -2.418,
            "centroid_lon": 114.112,
            "is_peatland": 1,
            "peat_depth_class": 2,
            "peatland_ratio": 0.86,
            "hotspot_count": 9,
            "max_frp": 44.1,
            "mean_frp": 22.8,
            "swvl1": 0.29,
            "swvl3": 0.34,
            "tropomi_co": 0.031,
            "lst_night_anom": 1.6,
            "canal_dist_km": 0.9,
            "burn_scar_ratio": 0.07,
            "forest_ratio": 0.41,
            "shrub_ratio": 0.38,
            "duration_days": 0.50,
            "scenario_tag": "Kuadran 2: Singkat + Lahan Gambut",
        },
        {
            "event_id": "KTG_2019_00685",
            "year": 2019,
            "split": "test",
            "centroid_lat": -1.523,
            "centroid_lon": 112.948,
            "is_peatland": 0,
            "peat_depth_class": 0,
            "peatland_ratio": 0.12,
            "hotspot_count": 84,
            "max_frp": 168.5,
            "mean_frp": 61.3,
            "swvl1": 0.16,
            "swvl3": 0.21,
            "tropomi_co": 0.038,
            "lst_night_anom": 3.4,
            "canal_dist_km": 5.6,
            "burn_scar_ratio": 0.24,
            "forest_ratio": 0.45,
            "shrub_ratio": 0.25,
            "duration_days": 30.49,
            "scenario_tag": "Kuadran 3: Lama + Tanah Mineral",
        },
        {
            "event_id": "KTG_2019_00708",
            "year": 2019,
            "split": "test",
            "centroid_lat": -2.764,
            "centroid_lon": 114.328,
            "is_peatland": 1,
            "peat_depth_class": 4,
            "peatland_ratio": 0.97,
            "hotspot_count": 215,
            "max_frp": 146.2,
            "mean_frp": 54.7,
            "swvl1": 0.11,
            "swvl3": 0.14,
            "tropomi_co": 0.044,
            "lst_night_anom": 4.9,
            "canal_dist_km": 3.8,
            "burn_scar_ratio": 0.34,
            "forest_ratio": 0.39,
            "shrub_ratio": 0.21,
            "duration_days": 38.50,
            "scenario_tag": "Kuadran 4: Lama + Gambut Dalam (>30 Hari)",
        },
        {
            "event_id": "KTG_2023_01104",
            "year": 2023,
            "split": "test",
            "centroid_lat": -2.891,
            "centroid_lon": 113.892,
            "is_peatland": 1,
            "peat_depth_class": 4,
            "peatland_ratio": 0.94,
            "hotspot_count": 310,
            "max_frp": 182.0,
            "mean_frp": 67.4,
            "swvl1": 0.09,
            "swvl3": 0.12,
            "tropomi_co": 0.049,
            "lst_night_anom": 5.6,
            "canal_dist_km": 4.5,
            "burn_scar_ratio": 0.41,
            "forest_ratio": 0.33,
            "shrub_ratio": 0.20,
            "duration_days": 46.00,
            "scenario_tag": "El Niño 2023: Smoldering Gambut Dalam",
        },
        {
            "event_id": "KTG_2023_01142",
            "year": 2023,
            "split": "test",
            "centroid_lat": -2.215,
            "centroid_lon": 113.410,
            "is_peatland": 1,
            "peat_depth_class": 3,
            "peatland_ratio": 0.78,
            "hotspot_count": 48,
            "max_frp": 92.3,
            "mean_frp": 39.5,
            "swvl1": 0.18,
            "swvl3": 0.22,
            "tropomi_co": 0.036,
            "lst_night_anom": 2.9,
            "canal_dist_km": 1.6,
            "burn_scar_ratio": 0.16,
            "forest_ratio": 0.36,
            "shrub_ratio": 0.40,
            "duration_days": 11.50,
            "scenario_tag": "Gambut Sedang: Penjalaran Terkendali Kanal",
        },
        {
            "event_id": "KTG_2018_00214",
            "year": 2018,
            "split": "train",
            "centroid_lat": -1.965,
            "centroid_lon": 113.120,
            "is_peatland": 0,
            "peat_depth_class": 0,
            "peatland_ratio": 0.08,
            "hotspot_count": 14,
            "max_frp": 55.0,
            "mean_frp": 27.1,
            "swvl1": 0.25,
            "swvl3": 0.30,
            "tropomi_co": 0.031,
            "lst_night_anom": 1.8,
            "canal_dist_km": 3.1,
            "burn_scar_ratio": 0.09,
            "forest_ratio": 0.22,
            "shrub_ratio": 0.58,
            "duration_days": 1.50,
            "scenario_tag": "Semak Mineral: Api Permukaan Cepat",
        },
        {
            "event_id": "KTG_2023_01189",
            "year": 2023,
            "split": "test",
            "centroid_lat": -2.612,
            "centroid_lon": 114.485,
            "is_peatland": 1,
            "peat_depth_class": 3,
            "peatland_ratio": 0.89,
            "hotspot_count": 128,
            "max_frp": 119.8,
            "mean_frp": 48.9,
            "swvl1": 0.13,
            "swvl3": 0.17,
            "tropomi_co": 0.041,
            "lst_night_anom": 4.1,
            "canal_dist_km": 2.9,
            "burn_scar_ratio": 0.29,
            "forest_ratio": 0.44,
            "shrub_ratio": 0.21,
            "duration_days": 22.00,
            "scenario_tag": "KHG Pesisir Selatan: Bara Gambut Bertahan",
        },
    ]
    df = pd.DataFrame(rows)
    df["y_log"] = np.log1p(df["duration_days"])
    return df


# ==============================================================================
# PEMUATAN MODEL & ARTEFAK LOKAL
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_local_assets(artifacts_dir_str: str):
    artifacts_dir = Path(artifacts_dir_str)
    assets = {
        "mode": "STANDALONE_CALIBRATED_DEMO",
        "model": None,
        "model_path": None,
        "selected_features": None,
        "scaler": None,
        "df": None,
        "preds_df": None,
        "artifacts_dir": artifacts_dir,
    }

    # 1. Cari file model XGBoost di artifacts/models/
    models_dir = artifacts_dir / "models"
    if models_dir.exists():
        model_patterns = ["*.json", "*.ubj", "*.model", "*.joblib", "*.pkl"]
        found_models = []
        for pat in model_patterns:
            for p in sorted(models_dir.glob(pat)):
                name_low = p.name.lower()
                if any(
                    k in name_low
                    for k in ["feature", "meta", "scaler", "config", "optuna", "vif"]
                ):
                    continue
                found_models.append(p)

        for mp in found_models:
            try:
                if mp.suffix in [".json", ".ubj", ".model"] and xgb is not None:
                    booster = xgb.Booster()
                    booster.load_model(str(mp))
                    assets["model"] = booster
                    assets["model_path"] = str(mp)
                    break
                elif mp.suffix in [".joblib", ".pkl"]:
                    if joblib is not None and mp.suffix == ".joblib":
                        obj = joblib.load(mp)
                    else:
                        with open(mp, "rb") as f:
                            obj = pickle.load(f)
                    if isinstance(obj, dict) and "model" in obj:
                        assets["model"] = obj["model"]
                        assets["selected_features"] = obj.get(
                            "selected_features"
                        ) or obj.get("features")
                        assets["scaler"] = obj.get("scaler")
                    else:
                        assets["model"] = obj
                    assets["model_path"] = str(mp)
                    break
            except Exception:
                continue

        # Cari metadata fitur terpilih (GA + VIF <= 10)
        for meta_p in sorted(models_dir.glob("*.json")):
            if meta_p.name == (
                Path(assets["model_path"]).name if assets["model_path"] else ""
            ):
                continue
            try:
                with open(meta_p, "r", encoding="utf-8") as f:
                    meta_obj = json.load(f)
                if isinstance(meta_obj, dict):
                    feats = (
                        meta_obj.get("selected_features")
                        or meta_obj.get("ga_selected_features")
                        or meta_obj.get("features")
                    )
                    if isinstance(feats, list) and len(feats) > 0:
                        assets["selected_features"] = feats
                        break
                elif (
                    isinstance(meta_obj, list)
                    and len(meta_obj) > 0
                    and isinstance(meta_obj[0], str)
                ):
                    assets["selected_features"] = meta_obj
                    break
            except Exception:
                continue

    # 2. Muat events_metadata + fitur fusi lokal (segearth & st_latent)
    meta_candidates = [
        artifacts_dir / "events_metadata.parquet",
        artifacts_dir / "events_metadata.csv",
        artifacts_dir / "events_metadata" / "events_metadata.parquet",
        artifacts_dir / "events_metadata" / "events_metadata.csv",
    ]
    meta_file = next((p for p in meta_candidates if p.exists()), None)
    if meta_file is not None:
        df = (
            pd.read_parquet(meta_file)
            if meta_file.suffix == ".parquet"
            else pd.read_csv(meta_file)
        )
        geom_p = artifacts_dir / "segearth_geom_features.parquet"
        st_p = artifacts_dir / "st_latent_features.parquet"
        if geom_p.exists():
            df_geom = pd.read_parquet(geom_p)
            overlap = [
                c for c in df_geom.columns if c in df.columns and c != "event_id"
            ]
            df = df.merge(df_geom.drop(columns=overlap), on="event_id", how="left")
        if st_p.exists():
            df_st = pd.read_parquet(st_p)
            overlap = [c for c in df_st.columns if c in df.columns and c != "event_id"]
            df = df.merge(df_st.drop(columns=overlap), on="event_id", how="left")
        assets["df"] = df

    preds_p = artifacts_dir / "final_test_predictions.parquet"
    if preds_p.exists():
        assets["preds_df"] = pd.read_parquet(preds_p)

    if assets["model"] is not None and assets["df"] is not None:
        assets["mode"] = "LOCAL_ARTIFACTS_XGBOOST"
    elif assets["df"] is not None:
        assets["mode"] = "LOCAL_METADATA_CALIBRATED"
    else:
        assets["df"] = create_builtin_demo_dataset()
        assets["mode"] = "STANDALONE_CALIBRATED_DEMO"

    return assets


def predict_duration_from_row(row: pd.Series, assets: dict) -> tuple[float, float, str]:
    """
    Menghitung prediksi durasi kebakaran (hari) dan y_log = ln(1 + D).
    Menggunakan model XGBoost lokal jika tersedia, atau persamaan terkalibrasi fisika-satelit.
    """
    model = assets.get("model")
    sel_feats = assets.get("selected_features")
    scaler = assets.get("scaler")

    if model is not None:
        try:
            if sel_feats is None and xgb is not None and isinstance(model, xgb.Booster):
                sel_feats = model.feature_names
            if sel_feats is None and hasattr(model, "feature_names_in_"):
                sel_feats = list(model.feature_names_in_)

            if sel_feats is not None and all(f in row.index for f in sel_feats):
                X = pd.DataFrame([row[sel_feats].to_dict()]).fillna(0.0)
                if scaler is not None:
                    X_vals = scaler.transform(X)
                    X = pd.DataFrame(X_vals, columns=sel_feats)
                if xgb is not None and isinstance(model, xgb.Booster):
                    dmat = xgb.DMatrix(X, feature_names=sel_feats)
                    y_log_pred = float(model.predict(dmat)[0])
                else:
                    y_log_pred = float(model.predict(X)[0])
                y_log_pred = max(np.log1p(0.5), min(y_log_pred, np.log1p(120.0)))
                return (
                    float(np.expm1(y_log_pred)),
                    y_log_pred,
                    "Asymmetric XGBoost (Artefak Lokal)",
                )
        except Exception:
            pass

    # Calibrated Physics-Informed Surrogate Model (Asymmetric-weighted calibration)
    default_depth = 2.0 if int(row.get("is_peatland", 0) or 0) == 1 else 0.0
    peat_depth = to_peat_depth_num(row.get("peat_depth_class", default_depth), default=default_depth)
    peat_ratio = float(
        row.get("peatland_ratio", 0.85 if row.get("is_peatland", 0) == 1 else 0.05)
    )
    hotspots = float(row.get("hotspot_count", 15))
    max_frp = float(row.get("max_frp", 50.0))
    swvl1 = float(row.get("swvl1", 0.22))
    tropomi_co = float(row.get("tropomi_co", 0.032))
    lst_anom = float(row.get("lst_night_anom", 1.8))
    canal_dist = float(row.get("canal_dist_km", 2.5))
    burn_scar = float(row.get("burn_scar_ratio", 0.10))

    drought_factor = max(0.0, (0.32 - swvl1) / 0.23)
    co_factor = max(0.0, (tropomi_co - 0.028) / 0.020)
    thermal_factor = max(0.0, lst_anom / 5.0)
    hotspot_factor = np.log1p(hotspots) / np.log1p(300.0)
    frp_factor = min(1.5, max_frp / 150.0)
    canal_exposure = min(1.5, canal_dist / 4.0)

    # Kombinasi non-linear smoldering gambut vs surface mineral fire
    peat_persistence = (
        (0.35 + 0.65 * peat_ratio)
        * (1.0 + 0.42 * peat_depth)
        * (0.55 + 0.85 * drought_factor + 0.65 * co_factor + 0.45 * thermal_factor)
        * (0.75 + 0.35 * canal_exposure)
    )
    surface_intensity = (
        0.45 + 1.45 * hotspot_factor + 0.55 * frp_factor + 0.65 * burn_scar
    ) * (0.70 + 0.60 * drought_factor)

    raw_days = 0.50 + (surface_intensity**1.45) * (peat_persistence**1.35) * 1.15
    # Asymmetric safety margin (alpha_under = 3.239) untuk mencegah underestimation pada gambut dalam
    if peat_depth >= 3 and drought_factor > 0.55:
        raw_days *= 1.12

    pred_days = float(np.clip(raw_days, 0.50, 90.0))
    y_log_pred = float(np.log1p(pred_days))
    return pred_days, y_log_pred, "Surrogate Terkalibrasi Hibrida (Mode Demo Lokal)"


# ==============================================================================
# VISUALISASI SPASIAL & SENSOR 72 JAM
# ==============================================================================
def render_spatial_panels(event_id: str, row: pd.Series, artifacts_dir: Path):
    """Memuat mask segmentasi 6 kelas & komposit SWIR riil jika ada, atau membuat simulasi grid 30x30 km."""
    seg_file = artifacts_dir / "seg_masks" / f"{event_id}.npz"
    swir_file = artifacts_dir / "swir_nir_red_composites" / f"{event_id}.npz"

    print(f"seg_file: {seg_file}")
    print(f"swir_file: {swir_file}")

    swir_rgb = None
    seg_mask = None
    has_real_swir = False
    has_real_seg = False

    if swir_file.exists():
        try:
            with np.load(swir_file, allow_pickle=True) as z:
                for key in [
                    "composites",
                    "swir_nir_red",
                    "composite",
                    "image",
                    "rgb",
                    "arr_0",
                ]:
                    if key in z.files:
                        arr = np.asarray(z[key])
                        if arr.ndim == 4:
                            # Ambil frame terakhir yang paling valid/terbaru (index -1)
                            arr = arr[-1]
                        if arr.ndim == 3 and arr.shape[-1] >= 3:
                            rgb = arr[..., :3].astype(float)
                            swir_rgb = np.clip(
                                rgb if np.nanmax(rgb) <= 1.0 else rgb / 255.0, 0.0, 1.0
                            )
                            has_real_swir = True
                            break
                        elif arr.ndim == 3 and arr.shape[0] >= 3:
                            rgb = np.transpose(arr[:3], (1, 2, 0)).astype(float)
                            swir_rgb = np.clip(
                                rgb if np.nanmax(rgb) <= 1.0 else rgb / 255.0, 0.0, 1.0
                            )
                            has_real_swir = True
                            break
        except Exception as e:
            print(f"[WARN] Gagal memuat SWIR {event_id}: {e}")
            swir_rgb = None
            has_real_swir = False

        if seg_file.exists():
            try:
                with np.load(seg_file, allow_pickle=True) as z:
                    for key in ["mask", "seg_mask", "pred_mask", "arr_0"]:
                        if key in z.files:
                            m = np.asarray(z[key])
                            if m.ndim == 3:
                                m = m[0]
                            if m.ndim == 2:
                                seg_mask = np.nan_to_num(m, nan=5.0).astype(int)
                                has_real_seg = True
                                break
            except Exception as e:
                print(f"[WARN] Gagal memuat seg_mask {event_id}: {e}")
                seg_mask = None
                has_real_seg = False

    is_synthetic = not (has_real_swir and has_real_seg)

    if swir_rgb is None or seg_mask is None:
        seed = abs(hash(str(event_id))) % (2**32)
        rng = np.random.default_rng(seed)
        H, W = 120, 120
        y, x = np.ogrid[:H, :W]
        cy, cx = H // 2 + rng.integers(-10, 10), W // 2 + rng.integers(-10, 10)
        dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)

        hotspots = float(row.get("hotspot_count", 25))
        burn_r = float(row.get("burn_scar_ratio", 0.12))
        fire_radius = np.clip(4 + np.log1p(hotspots) * 2.2, 4, 24)
        scar_radius = fire_radius + np.clip(burn_r * 45, 5, 28)

        # Bangun mask 6 kelas SegEarth-OV3
        seg_mask = np.full((H, W), 2, dtype=int)  # Default: Hutan (2)
        shrub_noise = rng.random((H, W))
        seg_mask[shrub_noise > 0.55] = 3  # Semak (3)

        # Kanal / Sungai darat (4)
        canal_y = int(np.clip(cy + row.get("canal_dist_km", 2.5) * 6, 10, H - 10))
        seg_mask[canal_y - 1 : canal_y + 2, :] = 4
        seg_mask[:, int(W * 0.25) : int(W * 0.25) + 2] = 4

        # Burn scar (1) & Api aktif (0)
        noise_blob = rng.normal(0, 3.0, (H, W))
        seg_mask[(dist + noise_blob) <= scar_radius] = 1
        seg_mask[(dist + noise_blob * 0.6) <= fire_radius] = 0

        # Awan tipis di sudut (5)
        seg_mask[0:14, 0:18] = 5

        # Bangun komposit false-color SWIR-NIR-Red
        swir_rgb = np.zeros((H, W, 3), dtype=float)
        palette = [mcolors.to_rgb(c) for c in CLASS_COLORS]
        for cls_idx, rgb in enumerate(palette):
            m = seg_mask == cls_idx
            for ch in range(3):
                swir_rgb[..., ch][m] = np.clip(rgb[ch] * 0.85 + rng.normal(0, 0.04, m.sum()), 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=120)
    axes[0].imshow(swir_rgb)
    title_suffix = " [Simulasi]" if not has_real_swir else ""
    axes[0].set_title(f"Komposit SWIR–NIR–Red (30×30 km){title_suffix}\n{event_id}", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Grid X (3 km/sel)")
    axes[0].set_ylabel("Grid Y (3 km/sel)")

    cmap = mcolors.ListedColormap(CLASS_COLORS)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    im = axes[1].imshow(seg_mask, cmap=cmap, norm=norm)
    seg_suffix = " [Simulasi]" if not has_real_seg else ""
    axes[1].set_title(f"Segmentasi 6 Kelas SegEarth-OV3{seg_suffix}\n(Cloud- & Hydro-Aware)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Grid X (3 km/sel)")
    axes[1].set_yticks([])

    cbar = fig.colorbar(im, ax=axes[1], ticks=[0, 1, 2, 3, 4, 5], fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    plt.tight_layout()

    spatial_meta = {
        "is_synthetic": is_synthetic,
        "has_real_swir": has_real_swir,
        "has_real_seg": has_real_seg,
    }
    return fig, spatial_meta


def render_72h_sensor_series(row: pd.Series):
    """Menampilkan evolusi sinyal multi-sensor 72 jam pertama (jendela observasi awal)."""
    steps = ["0j", "12j", "24j", "36j", "48j", "60j", "72j"]
    co_peak = float(row.get("tropomi_co", 0.036))
    swvl1_base = float(row.get("swvl1", 0.18))
    lst_peak = float(row.get("lst_night_anom", 2.8))

    co_series = np.linspace(0.027, co_peak, 7) + np.array(
        [0, 0.001, 0.002, 0.003, 0.002, 0.001, 0.0]
    )
    swvl_series = np.linspace(swvl1_base + 0.03, swvl1_base, 7)
    lst_series = np.linspace(0.8, lst_peak, 7)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=co_series,
            mode="lines+markers",
            name="TROPOMI CO (mol/m²)",
            line=dict(color="#d95f02", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=swvl_series,
            mode="lines+markers",
            name="ERA5-Land swvl1 (m³/m³)",
            line=dict(color="#1f78b4", width=3),
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=lst_series / 15.0,
            mode="lines+markers",
            name="Anomali LST Malam (skala 1/15 K)",
            line=dict(color="#e31a1c", width=2, dash="dot"),
            yaxis="y2",
        )
    )

    fig.update_layout(
        title="Dinamika Sinyal Multisensor 72 Jam Pertama (Input ST-Transformer)",
        xaxis_title="Jendela Waktu Observasi Awal",
        yaxis=dict(title="Kolom Gas CO (mol/m²)"),
        yaxis2=dict(
            title="Kelembapan Tanah / Indeks Termal", overlaying="y", side="right"
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=330,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


PEAT_DEPTH_MAP = {
    "mineral": 0,
    "non_peat": 0,
    "dangkal_<50cm": 1,
    "dangkal": 1,
    "sedang_50_100cm": 2,
    "sedang": 2,
    "dalam_100_200cm": 3,
    "dalam": 3,
    "sangat_dalam_>200cm": 4,
    "sangat_dalam": 4,
}

def to_peat_depth_num(val, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float(default)
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip().lower()
    if not s or s in {"nan", "none", "null"}:
        return float(default)
    if s in PEAT_DEPTH_MAP:
        return float(PEAT_DEPTH_MAP[s])
    try:
        return float(s)
    except ValueError:
        return float(default)


def parse_peat_depth_class(val, default: int = 0) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip().lower()
    if not s or s in {"nan", "none", "null"}:
        return default
    if s in PEAT_DEPTH_MAP:
        return PEAT_DEPTH_MAP[s]
    try:
        return int(float(s))
    except ValueError:
        return default

@st.cache_data(show_spinner=False)
def get_available_spatial_ids(artifacts_dir_str: str) -> set[str]:
  art_dir = Path(artifacts_dir_str)
  swir_dir = art_dir / "swir_nir_red_composites"
  seg_dir = art_dir / "seg_masks"
  if not swir_dir.exists() or not seg_dir.exists():
    return set()
  swir_ids = {p.stem for p in swir_dir.glob("*.npz")}
  seg_ids = {p.stem for p in seg_dir.glob("*.npz")}
  return swir_ids & seg_ids


# ==============================================================================
# MAIN APPLICATION UI
# ==============================================================================
def main():
    st.sidebar.title("🔥 Sistem Prediksi Karhutla")
    st.sidebar.caption(
        "Arsitektur Hibrida: **SegEarth-OV3 + ST-Transformer + Weighted Asymmetric XGBoost**"
    )

    custom_path = st.sidebar.text_input(
        "Path Direktori Proyek Lokal (Opsional):",
        value="",
        placeholder=r"c:\Users\ASUS\Ilmu\Pembelajaran\Proyek\wildfire_peat_duration",
    )
    base_dir, artifacts_dir = detect_project_paths(custom_path)
    assets = load_local_assets(str(artifacts_dir))

    st.sidebar.markdown("---")
    st.sidebar.subheader("Status Artefak Lokal")
    if assets["mode"] == "LOCAL_ARTIFACTS_XGBOOST":
        st.sidebar.success("✅ Mode Produksi Lokal Aktif (XGBoost + Metadata)")
        st.sidebar.caption(f"Model: `{Path(assets['model_path']).name}`")
    elif assets["mode"] == "LOCAL_METADATA_CALIBRATED":
        st.sidebar.info("ℹ️ Metadata Lokal Ditemukan (Kalibrasi Hibrida)")
    else:
        st.sidebar.warning("⚠️ Mode Standalone Demo (Dataset Sampel 4 Kuadran)")
        st.sidebar.caption(
            "Letakkan `app.py` di root folder proyek agar otomatis membaca `artifacts/`."
        )

    st.sidebar.caption(f"Direktori Artefak: `{artifacts_dir}`")
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Spesifikasi Teknis:**\n"
        "- Target: `duration_days` ($y = \\ln(1+D)$)\n"
        "- Loss Asimetris: $\\alpha_{\\text{under}} = 3.239$\n"
        "- Seleksi Fitur: GA + VIF $\\le 10$\n"
        "- Domain Grid: $30 \\times 30$ km ($10 \\times 10$ sel @ 3 km)"
    )

    # Header Utama
    st.title(
        "🔥 Prototipe Sistem Peringatan Dini Durasi Kebakaran Hutan & Lahan Gambut"
    )
    st.markdown(
        "Aplikasi demo lokal untuk menguji model prediksi durasi kebakaran (**containment time** dalam satuan hari) "
        "pada ekosistem tanah mineral dan lahan gambut Kalimantan Tengah sejak **72 jam pertama** titik panas terdeteksi."
    )

    df = assets["df"].copy()

    tab1, tab2, tab3 = st.tabs(
        [
            "📍 1. Uji Kejadian & Skenario Lapangan",
            "🎛️ 2. Simulator Interaktif (What-If)",
            "📂 3. Prediksi Batch (Unggah Berkas)",
        ]
    )

    # ==========================================================================
    # TAB 1: EKSPLORER KEJADIAN DATASET & SKENARIO 4 KUADRAN
    # ==========================================================================
    with tab1:
        col_f1, col_f2, col_f3 = st.columns([1.2, 1.2, 2.0])
        with col_f1:
            eco_filter = st.selectbox(
                "Filter Ekosistem:",
                ["Semua Ekosistem", "Lahan Gambut (Peatland)", "Tanah Mineral"],
            )
        with col_f2:
            if "split" in df.columns:
                split_opts = ["Semua Split"] + sorted(
                    df["split"].dropna().unique().tolist()
                )
                split_filter = st.selectbox("Filter Subset Data:", split_opts)
            else:
                split_filter = "Semua Split"
        with col_f3:
            filtered_df = df.copy()
            available_spatial_ids = get_available_spatial_ids(str(artifacts_dir))
            only_with_media = st.checkbox(
                "Hanya tampilkan kejadian yang memiliki citra komposit & mask segmentasi (.npz)",
                value=bool(len(available_spatial_ids) > 0),
            )

            if only_with_media and available_spatial_ids:
                filtered_df = filtered_df[
                    filtered_df["event_id"].astype(str).isin(available_spatial_ids)
                ]
            if (
                eco_filter == "Lahan Gambut (Peatland)"
                and "is_peatland" in filtered_df.columns
            ):
                filtered_df = filtered_df[filtered_df["is_peatland"] == 1]
            elif eco_filter == "Tanah Mineral" and "is_peatland" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["is_peatland"] == 0]
            if split_filter != "Semua Split" and "split" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["split"] == split_filter]
            if len(filtered_df) == 0:
                filtered_df = df.copy()

            event_ids = filtered_df["event_id"].astype(str).tolist()
            selected_id = st.selectbox("Pilih ID Kejadian Kebakaran:", event_ids)

        row = filtered_df[filtered_df["event_id"].astype(str) == selected_id].iloc[0]
        pred_days, y_log_pred, engine_label = predict_duration_from_row(row, assets)

        # Jika ada prediksi resmi di final_test_predictions.parquet, tampilkan juga
        official_pred = None
        if assets["preds_df"] is not None and "event_id" in assets["preds_df"].columns:
            match = assets["preds_df"][
                assets["preds_df"]["event_id"].astype(str) == selected_id
            ]
            if len(match) > 0:
                for col_cand in [
                    "pred_duration_days",
                    "y_pred_days",
                    "pred_days",
                    "prediction",
                ]:
                    if col_cand in match.columns:
                        official_pred = float(match.iloc[0][col_cand])
                        break

        actual_days = (
            float(row["duration_days"])
            if "duration_days" in row.index and pd.notna(row["duration_days"])
            else None
        )
        is_peat = int(row.get("is_peatland", 0))
        risk_title, risk_color, risk_action = classify_operational_risk(
            pred_days, is_peat
        )

        # Kartu Metrik Utama
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Prediksi Durasi Model",
            f"{pred_days:.2f} hari",
            delta=f"y_log = {y_log_pred:.3f}",
        )
        if official_pred is not None:
            m2.metric("Prediksi Artefak Uji Resmi", f"{official_pred:.2f} hari")
        elif actual_days is not None:
            err = pred_days - actual_days
            m2.metric(
                "Durasi Aktual (Ground Truth)",
                f"{actual_days:.2f} hari",
                delta=f"Selisih: {err:+.2f} hari",
                delta_color="inverse",
            )
        else:
            m2.metric("Durasi Aktual", "N/A")

        depth_val = row.get("peat_depth_class", 0)
        depth_num = parse_peat_depth_class(depth_val, default=0)
        depth_label = (
            str(depth_val)
            if isinstance(depth_val, str) and depth_val.strip()
            else str(depth_num)
        )

        m3.metric(
            "Ekosistem & Kedalaman Gambut",
            "Lahan Gambut" if is_peat == 1 else "Tanah Mineral",
            delta=f"Kelas KHG: {depth_label} ({float(row.get('peatland_ratio', 0)) * 100:.0f}%)",
        )
        m4.metric(
            "Titik Panas & FRP Puncak",
            f"{int(row.get('hotspot_count', 0))} titik",
            delta=f"Max FRP: {float(row.get('max_frp', 0)):.1f} MW",
        )

        st.markdown(
            f"""
            <div style="padding: 14px 18px; border-radius: 8px; border-left: 6px solid {risk_color}; background-color: rgba(128,128,128,0.08); margin: 10px 0 18px 0;">
                <strong style="color:{risk_color}; font-size:1.05rem;">Status Peringatan Dini: {risk_title}</strong><br/>
                <span style="font-size:0.95rem;"><strong>Rekomendasi Operasi Mitigasi:</strong> {risk_action}</span><br/>
                <span style="font-size:0.82rem; opacity:0.8;">Engine Inferensi: {engine_label} | Koordinat: ({float(row.get("centroid_lat", -2.2)):.3f}°, {float(row.get("centroid_lon", 113.9)):.3f}°)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Panel Visualisasi Spasial & Deret Waktu
        vis_col1, vis_col2 = st.columns([1.15, 1.0])
        with vis_col1:
            fig_spatial, spatial_meta = render_spatial_panels(selected_id, row, artifacts_dir)
            st.pyplot(fig_spatial)
            plt.close(fig_spatial)
            if spatial_meta["is_synthetic"]:
                st.caption(
                    "⚠️ Citra komposit / mask segmentasi `.npz` untuk kejadian ini belum tersedia di `artifacts/`, "
                    "sehingga panel menampilkan simulasi grid prosedural berdasarkan atribut kejadian."
                )
            else:
                st.caption("✅ Menampilkan data komposit & segmentasi `.npz` tersimpan pada direktori artefak.")
        with vis_col2:
            fig_ts = render_72h_sensor_series(row)
            st.plotly_chart(fig_ts, use_container_width=True)

        # Peta Sebaran Kejadian Kalimantan Tengah
        if {"centroid_lat", "centroid_lon"}.issubset(filtered_df.columns):
            st.subheader("Peta Klaster Kejadian Kebakaran Kalimantan Tengah")
            map_df = filtered_df.copy()
            map_df["Ekosistem"] = np.where(
                map_df.get("is_peatland", 0) == 1, "Lahan Gambut", "Tanah Mineral"
            )
            map_df["Durasi (Hari)"] = map_df.get("duration_days", 1.0).fillna(1.0)
            map_kwargs = dict(
                data_frame=map_df.head(300),
                lat="centroid_lat",
                lon="centroid_lon",
                color="Ekosistem",
                size="Durasi (Hari)",
                hover_name="event_id",
                hover_data={"Durasi (Hari)": ":.2f", "year": True},
                color_discrete_map={
                    "Lahan Gambut": "#d95f02",
                    "Tanah Mineral": "#1b9e77",
                },
                zoom=6.2,
                center={"lat": -2.1, "lon": 113.8},
                height=380,
            )
            if hasattr(px, "scatter_map"):
                fig_map = px.scatter_map(**map_kwargs)
                fig_map.update_layout(
                    map_style="open-street-map", margin=dict(l=0, r=0, t=10, b=0)
                )
            else:
                fig_map = px.scatter_mapbox(**map_kwargs)
                fig_map.update_layout(
                    mapbox_style="open-street-map", margin=dict(l=0, r=0, t=10, b=0)
                )

            st.plotly_chart(fig_map, use_container_width=True)

    # ==========================================================================
    # TAB 2: SIMULATOR WHAT-IF INTERAKTIF
    # ==========================================================================
    with tab2:
        st.subheader("Simulator Interaktif Parameter Fisik, Hidrologi & Satelit")
        st.markdown(
            "Ubah parameter lingkungan dan bahan bakar di bawah ini untuk menyimulasikan bagaimana "
            "kedalaman gambut, kekeringan tanah (ERA5-Land), emisi CO (TROPOMI), dan sekat kanal memengaruhi "
            "prediksi durasi pemadaman kebakaran."
        )

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown("**1. Karakteristik Gambut & Bahan Bakar**")
            sim_peat = st.radio(
                "Jenis Ekosistem:", ["Lahan Gambut", "Tanah Mineral"], horizontal=True
            )
            is_peat_sim = 1 if sim_peat == "Lahan Gambut" else 0
            sim_depth = st.slider(
                "Kelas Kedalaman Gambut (KHG BIG):", 0, 4, 3 if is_peat_sim else 0
            )
            sim_peat_ratio = st.slider(
                "Proporsi Poligon Gambut di Klaster:",
                0.0,
                1.0,
                0.90 if is_peat_sim else 0.05,
                0.05,
            )
            sim_canal = st.slider(
                "Jarak ke Sekat Kanal / Sungai Darat (km):", 0.1, 6.0, 2.5, 0.1
            )

        with sc2:
            st.markdown("**2. Anomali Bawah Permukaan & Cuaca (72j)**")
            sim_swvl1 = st.slider(
                "Kelembapan Tanah ERA5 swvl1 (m³/m³):", 0.06, 0.42, 0.14, 0.01
            )
            sim_co = st.slider(
                "Konsentrasi Gas CO TROPOMI (mol/m²):", 0.025, 0.060, 0.040, 0.001
            )
            sim_lst = st.slider(
                "Anomali Suhu Permukaan Malam / LST (K):", 0.0, 7.0, 3.8, 0.2
            )

        with sc3:
            st.markdown("**3. Intensitas Termal & Tutupan Lahan**")
            sim_hotspots = st.slider("Jumlah Titik Panas (VIIRS/MODIS):", 1, 350, 95)
            sim_frp = st.slider(
                "Max Fire Radiative Power / FRP (MW):", 10.0, 250.0, 125.0, 5.0
            )
            sim_burn = st.slider(
                "Proporsi Burn Scar SegEarth-OV3:", 0.01, 0.60, 0.22, 0.01
            )

        sim_row = pd.Series(
            {
                "is_peatland": is_peat_sim,
                "peat_depth_class": sim_depth,
                "peatland_ratio": sim_peat_ratio,
                "canal_dist_km": sim_canal,
                "swvl1": sim_swvl1,
                "swvl3": min(0.45, sim_swvl1 + 0.04),
                "tropomi_co": sim_co,
                "lst_night_anom": sim_lst,
                "hotspot_count": sim_hotspots,
                "max_frp": sim_frp,
                "burn_scar_ratio": sim_burn,
            }
        )

        sim_days, sim_ylog, _ = predict_duration_from_row(sim_row, assets)
        sim_risk_title, sim_risk_color, sim_risk_action = classify_operational_risk(
            sim_days, is_peat_sim
        )

        st.markdown("---")
        res1, res2 = st.columns([1.0, 2.2])
        with res1:
            st.metric(
                "Estimasi Durasi Pemadaman",
                f"{sim_days:.2f} hari",
                delta=f"y_log = {sim_ylog:.3f}",
            )
        with res2:
            st.markdown(
                f"""
                <div style="padding: 14px 18px; border-radius: 8px; border-left: 6px solid {sim_risk_color}; background-color: rgba(128,128,128,0.08);">
                    <strong style="color:{sim_risk_color}; font-size:1.05rem;">{sim_risk_title}</strong><br/>
                    <span>{sim_risk_action}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Grafik sensitivitas intervensi pembasahan gambut (Rewetting)
        swvl_grid = np.linspace(0.08, 0.38, 25)
        curve_days = []
        for s_val in swvl_grid:
            tmp = sim_row.copy()
            tmp["swvl1"] = s_val
            d_val, _, _ = predict_duration_from_row(tmp, assets)
            curve_days.append(d_val)

        fig_sens = go.Figure()
        fig_sens.add_trace(
            go.Scatter(
                x=swvl_grid,
                y=curve_days,
                mode="lines",
                name="Kurva Respons Durasi vs Kelembapan Tanah",
                line=dict(color="#1b7837", width=3),
            )
        )
        fig_sens.add_trace(
            go.Scatter(
                x=[sim_swvl1],
                y=[sim_days],
                mode="markers",
                name="Kondisi Simulasi Saat Ini",
                marker=dict(color="#d95f02", size=12, symbol="diamond"),
            )
        )
        fig_sens.update_layout(
            title="Analisis Sensitivitas Mitigasi: Dampak Pembasahan Gambut (Rewetting) terhadap Durasi Api",
            xaxis_title="Kelembapan Tanah Volumetrik ERA5-Land swvl1 (m³/m³)",
            yaxis_title="Prediksi Durasi Kebakaran (Hari)",
            height=330,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_sens, use_container_width=True)

    # ==========================================================================
    # TAB 3: PREDIKSI BATCH (UNGGAH BERKAS CSV / PARQUET)
    # ==========================================================================
    with tab3:
        st.subheader("Uji Inferensi Batch pada Data Kejadian Baru")
        st.markdown(
            "Unggah berkas `.csv` atau `.parquet` yang berisi fitur klaster kebakaran untuk menghitung "
            "prediksi durasi pemadaman (`pred_duration_days`) dan tingkat risiko operasional secara otomatis."
        )

        # Sediakan template CSV untuk diunduh penguji
        sample_csv = df[
            [
                c
                for c in [
                    "event_id",
                    "year",
                    "centroid_lat",
                    "centroid_lon",
                    "is_peatland",
                    "peat_depth_class",
                    "peatland_ratio",
                    "hotspot_count",
                    "max_frp",
                ]
                if c in df.columns
            ]
        ].head(10)

        st.download_button(
            label="⬇️ Unduh Contoh Berkas Uji (sample_events_input.csv)",
            data=sample_csv.to_csv(index=False).encode("utf-8"),
            file_name="sample_events_input.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader(
            "Unggah Berkas Kejadian (.csv atau .parquet):", type=["csv", "parquet"]
        )
        if uploaded is not None:
            try:
                in_df = (
                    pd.read_csv(uploaded)
                    if uploaded.name.endswith(".csv")
                    else pd.read_parquet(uploaded)
                )
                preds = []
                ylogs = []
                levels = []
                for _, r in in_df.iterrows():
                    d_p, yl_p, _ = predict_duration_from_row(r, assets)
                    lvl, _, _ = classify_operational_risk(
                        d_p, int(r.get("is_peatland", 0))
                    )
                    preds.append(round(d_p, 3))
                    ylogs.append(round(yl_p, 4))
                    levels.append(lvl)

                out_df = in_df.copy()
                out_df["pred_y_log"] = ylogs
                out_df["pred_duration_days"] = preds
                out_df["status_peringatan_dini"] = levels

                st.success(f"Berhasil memprediksi {len(out_df)} kejadian kebakaran!")
                st.dataframe(out_df, use_container_width=True)

                st.download_button(
                    label="⬇️ Unduh Hasil Prediksi (hasil_prediksi_durasi.csv)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_durasi.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Gagal memproses berkas: {exc}")


if __name__ == "__main__":
    main()
