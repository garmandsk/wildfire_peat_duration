"""NASA FIRMS to fire-duration inference pipeline.

The GEE and model stages follow the data contracts used by the project
notebooks, but are kept independent of notebook state and plotting code.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LAT_MIN = -3.65
LAT_MAX = 0.85
LON_MIN = 110.70
LON_MAX = 115.90
GRID_SIDE = 10
CELL_KM = 3.0
DT_HOURS = 12
L_IN = 6
IMG_SIZE = 512
EARTH_RADIUS_KM = 6371.0088
CLUSTER_RADIUS_KM = 5.0
CLUSTER_TIME_TOLERANCE_DAYS = 3.0
VIIRS_CONFIDENCE_LEVELS = ("low", "nominal", "high")
VIIRS_CONFIDENCE_RANK = {
    "low": 0,
    "l": 0,
    "nominal": 1,
    "n": 1,
    "high": 2,
    "h": 2,
}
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
ENV_FEATURE_NAMES = [
    "hotspot_count",
    "max_frp",
    "mean_bt",
    "idwfi",
    "night_lst_k",
    "night_lst_anom",
    "temp_2m",
    "dewpoint_2m",
    "u10",
    "v10",
    "precip",
    "runoff",
    "swvl1",
    "swvl2",
    "swvl3",
    "smap_sm_surface",
    "smap_sm_rootzone",
    "sar_vv",
    "sar_vh",
    "tropomi_co",
    "elev_m",
    "slope_deg",
    "aspect_deg",
    "peat_frac",
    "peat_depth_cm",
]
PROGRESS_STAGES = (
    "Ekstraksi GEE 72 Jam",
    "SegEarth-OV3",
    "ST-Transformer",
    "Asymmetric XGBoost",
)


class FirmsInputError(ValueError):
    """Raised when an uploaded FIRMS file cannot be normalized."""


class EarthEngineSetupError(RuntimeError):
    """Raised when Earth Engine configuration or authentication is unavailable."""


class InferenceArtifactError(RuntimeError):
    """Raised when a required local inference artifact is missing or invalid."""


def peat_depth_to_numeric(value: Any, default: int = 0) -> int:
    """Normalize project peat-depth labels and their numeric 0-4 equivalents."""
    if value is None:
        return default
    if isinstance(value, (int, float, np.number)):
        if pd.isna(value):
            return default
        numeric = float(value)
        if 0 <= numeric <= 4:
            return int(numeric)
        return default
    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null"}:
        return default
    if text in PEAT_DEPTH_MAP:
        return PEAT_DEPTH_MAP[text]
    try:
        numeric = float(text)
    except ValueError:
        return default
    return int(numeric) if 0 <= numeric <= 4 else default


def _file_payload(upload: Any) -> tuple[str, bytes]:
    if isinstance(upload, tuple) and len(upload) == 2:
        name, content = upload
        return str(name), bytes(content)
    name = str(getattr(upload, "name", "uploaded_firms.csv"))
    if hasattr(upload, "getvalue"):
        content = upload.getvalue()
    elif hasattr(upload, "read"):
        content = upload.read()
    else:
        raise FirmsInputError(f"Format objek unggahan tidak didukung: {name}")
    return name, bytes(content)


def _viirs_marker(value: Any) -> bool:
    text = str(value or "").upper()
    text = re.sub(r"\.(?:CSV|TXT)$", "", text)
    return bool(
        re.search(
            r"VIIRS|NOAA|J1V|VJ1|VJ2|N20|N21|SNPP|JPSS|(?<![A-Z0-9])SV(?![A-Z0-9])",
            text,
        )
    )


def _normalize_acq_time(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    text = text.removesuffix(".0")
    digits = re.sub(r"\D", "", text)
    if not digits or len(digits) > 4:
        return None
    digits = digits.zfill(4)
    hour, minute = int(digits[:2]), int(digits[2:])
    if hour > 23 or minute > 59:
        return None
    return digits


def _standardize_firms_file(
    filename: str,
    content: bytes,
    viirs_min_confidence: str = "high",
    modis_confidence_min: float = 90.0,
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    if not filename.lower().endswith((".csv", ".txt")):
        raise FirmsInputError(f"{filename}: hanya berkas .csv dan .txt yang didukung.")
    if not content:
        raise FirmsInputError(f"{filename}: berkas kosong.")
    try:
        raw = pd.read_csv(io.BytesIO(content), low_memory=False)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise FirmsInputError(f"{filename}: gagal membaca CSV FIRMS: {exc}") from exc

    raw.columns = [str(column).strip().lower() for column in raw.columns]
    required = {"latitude", "longitude", "acq_date", "acq_time", "confidence"}
    missing = required.difference(raw.columns)
    if missing:
        raise FirmsInputError(
            f"{filename}: kolom wajib tidak ditemukan: {', '.join(sorted(missing))}."
        )
    if "bright_ti4" not in raw.columns and "brightness" not in raw.columns:
        raise FirmsInputError(
            f"{filename}: diperlukan kolom bright_ti4 (VIIRS) atau brightness (MODIS)."
        )

    filename_viirs = _viirs_marker(filename)
    if "bright_ti4" in raw.columns:
        viirs_rows = pd.Series(True, index=raw.index)
    else:
        marker_columns = [
            column
            for column in ("instrument", "satellite", "sensor", "sensor_source")
            if column in raw.columns
        ]
        if marker_columns:
            metadata = raw[marker_columns].fillna("").astype(str).agg(" ".join, axis=1)
            viirs_rows = metadata.map(_viirs_marker)
        else:
            viirs_rows = pd.Series(False, index=raw.index)
        if filename_viirs:
            viirs_rows |= True

    frame = pd.DataFrame(index=raw.index)
    frame["latitude"] = pd.to_numeric(raw["latitude"], errors="coerce")
    frame["longitude"] = pd.to_numeric(raw["longitude"], errors="coerce")
    frame["frp"] = (
        pd.to_numeric(raw["frp"], errors="coerce") if "frp" in raw else np.nan
    )
    frame["confidence"] = raw["confidence"].astype(str).str.strip().str.lower()
    frame["sensor_source"] = np.where(viirs_rows, "VIIRS", "MODIS")

    if "bright_ti4" in raw.columns:
        viirs_bt = pd.to_numeric(raw["bright_ti4"], errors="coerce")
    else:
        viirs_bt = pd.Series(np.nan, index=raw.index)
    if "brightness" in raw.columns:
        modis_bt = pd.to_numeric(raw["brightness"], errors="coerce")
        viirs_bt = viirs_bt.fillna(modis_bt)
    else:
        modis_bt = pd.Series(np.nan, index=raw.index)
    frame["bt_fire"] = np.where(viirs_rows, viirs_bt, modis_bt)

    date_text = pd.to_datetime(raw["acq_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    time_text = raw["acq_time"].map(_normalize_acq_time)
    frame["timestamp"] = pd.to_datetime(
        date_text + " " + time_text.fillna(""),
        format="%Y-%m-%d %H%M",
        errors="coerce",
        utc=True,
    )
    latest_upload_ts = frame.loc[frame["timestamp"].notna(), "timestamp"].max()

    if "type" in raw.columns:
        type_mask = pd.to_numeric(raw["type"], errors="coerce").eq(0)
    else:
        type_mask = pd.Series(True, index=raw.index)
    confidence_ranks = frame["confidence"].map(VIIRS_CONFIDENCE_RANK)
    viirs_confidence = confidence_ranks.ge(VIIRS_CONFIDENCE_RANK[viirs_min_confidence])
    modis_confidence = pd.to_numeric(raw["confidence"], errors="coerce").ge(
        modis_confidence_min
    )
    confidence_mask = np.where(viirs_rows, viirs_confidence, modis_confidence)

    valid = (
        frame["latitude"].notna()
        & frame["longitude"].notna()
        & frame["timestamp"].notna()
        & frame["bt_fire"].notna()
        & frame["frp"].notna()
        & type_mask
        & confidence_mask
        & (frame["timestamp"] >= pd.Timestamp("2018-01-01", tz="UTC"))
    )
    frame = frame.loc[valid].copy()
    if frame.empty:
        return frame.reset_index(drop=True), latest_upload_ts
    return frame.reset_index(drop=True), latest_upload_ts


def load_and_cluster_firms(
    uploads: Iterable[Any],
    project_root: str | Path,
    khg_path: str | Path | None = None,
    cluster_radius_km: float = CLUSTER_RADIUS_KM,
    cluster_time_tolerance_days: float = CLUSTER_TIME_TOLERANCE_DAYS,
    viirs_min_confidence: str = "high",
    modis_confidence_min: float = 90.0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Normalize FIRMS uploads and report unrelated or malformed files separately."""
    try:
        cluster_radius_km = float(cluster_radius_km)
        cluster_time_tolerance_days = float(cluster_time_tolerance_days)
        modis_confidence_min = float(modis_confidence_min)
    except (TypeError, ValueError) as exc:
        raise FirmsInputError(
            "Parameter klaster/confidence harus berupa angka."
        ) from exc
    viirs_min_confidence = str(viirs_min_confidence).strip().lower()
    if not np.isfinite(cluster_radius_km) or cluster_radius_km <= 0:
        raise FirmsInputError(
            "Radius klaster harus berupa angka lebih besar dari 0 km."
        )
    if not np.isfinite(cluster_time_tolerance_days) or cluster_time_tolerance_days < 0:
        raise FirmsInputError("Toleransi waktu klaster tidak boleh negatif.")
    if viirs_min_confidence not in VIIRS_CONFIDENCE_LEVELS:
        raise FirmsInputError("Confidence minimum VIIRS harus low, nominal, atau high.")
    if not np.isfinite(modis_confidence_min) or not 0 <= modis_confidence_min <= 100:
        raise FirmsInputError(
            "Confidence minimum MODIS harus berada pada rentang 0–100."
        )

    payloads = [_file_payload(upload) for upload in uploads]
    if not payloads:
        raise FirmsInputError("Unggah minimal satu berkas FIRMS .csv atau .txt.")

    frames: list[pd.DataFrame] = []
    skipped_files: list[str] = []
    parsed_files = 0
    latest_upload_ts: pd.Timestamp | None = None
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "cluster_radius_km": cluster_radius_km,
                "cluster_time_tolerance_days": cluster_time_tolerance_days,
                "viirs_min_confidence": viirs_min_confidence,
                "modis_confidence_min": modis_confidence_min,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    for filename, content in sorted(payloads, key=lambda item: item[0].lower()):
        digest.update(filename.encode("utf-8"))
        digest.update(content)
        try:
            standardized, file_latest_ts = _standardize_firms_file(
                filename,
                content,
                viirs_min_confidence=viirs_min_confidence,
                modis_confidence_min=modis_confidence_min,
            )
        except FirmsInputError as exc:
            skipped_files.append(str(exc))
            continue
        parsed_files += 1
        if not standardized.empty:
            frames.append(standardized)
        if file_latest_ts is not None and (
            latest_upload_ts is None or file_latest_ts > latest_upload_ts
        ):
            latest_upload_ts = file_latest_ts

    columns = [
        "latitude",
        "longitude",
        "timestamp",
        "frp",
        "bt_fire",
        "sensor_source",
    ]
    if not frames:
        if parsed_files == 0:
            details = " | ".join(skipped_files)
            raise FirmsInputError(
                f"Tidak ada berkas FIRMS yang dapat diproses. {details}"
            )
        return pd.DataFrame(columns=columns), pd.DataFrame(), skipped_files
    points = pd.concat(frames, ignore_index=True)
    points = points[
        points["latitude"].between(LAT_MIN, LAT_MAX)
        & points["longitude"].between(LON_MIN, LON_MAX)
    ].copy()
    if points.empty:
        return points, pd.DataFrame(), skipped_files

    root = Path(project_root)
    if khg_path is None:
        khg_path = root / "raw_sources" / "khg" / "khg_kalteng.shp"
    try:
        points = _overlay_khg(points, Path(khg_path))
    except FirmsInputError as exc:
        if skipped_files:
            skipped_files.append(str(exc))
            raise FirmsInputError(
                f"Gagal memproses berkas FIRMS valid karena KHG tidak tersedia. "
                f"{' | '.join(skipped_files)}"
            ) from exc
        raise
    points, event_df = _cluster_events(
        points,
        latest_upload_ts,
        digest.hexdigest(),
        cluster_radius_km=cluster_radius_km,
        cluster_time_tolerance_days=cluster_time_tolerance_days,
    )
    if not event_df.empty:
        event_df = event_df.assign(
            cluster_radius_km=cluster_radius_km,
            cluster_time_tolerance_days=cluster_time_tolerance_days,
            viirs_min_confidence=viirs_min_confidence,
            modis_confidence_min=modis_confidence_min,
        )
    return points.reset_index(drop=True), event_df, skipped_files


def _depth_cm_from_landform(value: Any) -> float:
    text = "" if value is None or pd.isna(value) else str(value).lower()
    if "(> 700 cm" in text:
        return 750.0
    if "(500 cm" in text:
        return 600.0
    if "(300 cm" in text:
        return 400.0
    if "(200 cm" in text:
        return 250.0
    if "(100 cm" in text:
        return 150.0
    if "(50 cm" in text:
        return 75.0
    return 25.0


def _classify_landform(value: Any, usda1: Any = "") -> int:
    text = "" if value is None or pd.isna(value) else str(value).lower()
    soil = "" if usda1 is None or pd.isna(usda1) else str(usda1).lower()
    if any(tag in text for tag in ("(200 cm", "(300 cm", "(500 cm", "(> 700 cm")):
        return 4
    if "(100 cm" in text or "typic" in soil:
        return 3
    if "(50 cm" in text:
        return 2
    return 1


def _overlay_khg(points: pd.DataFrame, khg_path: Path) -> pd.DataFrame:
    if not khg_path.is_file():
        raise FirmsInputError(f"Shapefile KHG tidak ditemukan: {khg_path}")
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise FirmsInputError(
            "Overlay KHG memerlukan geopandas; instal dependensi dari env/requirements.txt."
        ) from exc

    khg = gpd.read_file(khg_path)
    if khg.empty:
        raise FirmsInputError(f"Shapefile KHG kosong: {khg_path}")
    if khg.crs is None:
        raise FirmsInputError(f"CRS tidak terdefinisi pada shapefile KHG: {khg_path}")
    khg = khg.to_crs("EPSG:4326")
    names = {str(column).lower(): column for column in khg.columns}
    landform_col = names.get("landform")
    usda_col = names.get("usda1")
    depth_col = names.get("depth_cm")
    class_col = names.get("peat_depth_class")
    if landform_col is None and depth_col is None and class_col is None:
        raise FirmsInputError(
            "Shapefile KHG harus memiliki kolom landform, depth_cm, atau peat_depth_class."
        )

    point_gdf = gpd.GeoDataFrame(
        points.reset_index(drop=True).copy(),
        geometry=gpd.points_from_xy(points["longitude"], points["latitude"]),
        crs="EPSG:4326",
    )
    khg["__peat_depth_num"] = 0
    if class_col is not None:
        khg["__peat_depth_num"] = khg[class_col].map(peat_depth_to_numeric)
    elif depth_col is not None:
        values = pd.to_numeric(khg[depth_col], errors="coerce").fillna(0)
        khg["__peat_depth_num"] = np.select(
            [values >= 200, values >= 100, values >= 50, values > 0],
            [4, 3, 2, 1],
            default=0,
        )
    elif landform_col is not None:
        depths = khg[landform_col].map(_depth_cm_from_landform)
        khg["__peat_depth_num"] = [
            _classify_landform(landform, khg.iloc[index][usda_col] if usda_col else "")
            for index, landform in enumerate(khg[landform_col])
        ]
        khg["__depth_cm"] = depths

    joined = gpd.sjoin(
        point_gdf,
        khg[["__peat_depth_num", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[~joined.index.duplicated(keep="first")].copy()
    joined["peat_depth_class"] = (
        pd.to_numeric(joined["__peat_depth_num"], errors="coerce").fillna(0).astype(int)
    )
    joined["is_peatland"] = joined["peat_depth_class"].gt(0).astype(int)
    return pd.DataFrame(
        joined.drop(
            columns=["geometry", "index_right", "__peat_depth_num"], errors="ignore"
        )
    )


def _cluster_events(
    points: pd.DataFrame,
    latest_upload_ts: pd.Timestamp | None,
    upload_fingerprint: str,
    cluster_radius_km: float = CLUSTER_RADIUS_KM,
    cluster_time_tolerance_days: float = CLUSTER_TIME_TOLERANCE_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if points.empty:
        return points, pd.DataFrame()
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from sklearn.neighbors import BallTree
    except ImportError as exc:
        raise FirmsInputError(
            "Klastering memerlukan scipy dan scikit-learn dari env/requirements.txt."
        ) from exc

    coords = np.radians(points[["latitude", "longitude"]].to_numpy(dtype=float))
    tree = BallTree(coords, metric="haversine")
    radius = cluster_radius_km / EARTH_RADIUS_KM
    neighbors = tree.query_radius(coords, r=radius)
    timestamps = (
        pd.to_datetime(points["timestamp"], utc=True)
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    time_limit_ns = int(pd.Timedelta(days=cluster_time_tolerance_days).value)
    edge_rows: list[int] = []
    edge_cols: list[int] = []
    for index, candidates in enumerate(neighbors):
        for candidate in candidates:
            other = int(candidate)
            if other <= index:
                continue
            if abs(int(timestamps[index]) - int(timestamps[other])) <= time_limit_ns:
                edge_rows.extend((index, other))
                edge_cols.extend((other, index))

    adjacency = coo_matrix(
        (
            np.ones(len(edge_rows), dtype=np.uint8),
            (edge_rows, edge_cols),
        ),
        shape=(len(points), len(points)),
    ).tocsr()
    _, labels = connected_components(adjacency, directed=False, return_labels=True)
    clustered = points.copy()
    clustered["_cluster_id"] = labels
    latest = latest_upload_ts or clustered["timestamp"].max()
    fingerprint = upload_fingerprint[:10]

    records: list[dict[str, Any]] = []
    sorted_clusters = clustered.groupby("_cluster_id")["timestamp"].min().sort_values()
    for event_number, cluster_id in enumerate(sorted_clusters.index, start=1):
        group = clustered[clustered["_cluster_id"] == cluster_id]
        alarm_date = group["timestamp"].min()
        weights = group["frp"].clip(lower=1.0).to_numpy(dtype=float)
        centroid_lat = float(np.average(group["latitude"], weights=weights))
        centroid_lon = float(np.average(group["longitude"], weights=weights))
        peat_ratio = float(group["is_peatland"].mean())
        depth_values = group["peat_depth_class"].mode()
        depth_class = int(depth_values.iloc[0]) if not depth_values.empty else 0
        obs_hours = max(0.0, (latest - alarm_date).total_seconds() / 3600.0)
        records.append(
            {
                "event_id": f"KTG_NRT_{alarm_date.year}_{fingerprint}_{event_number:04d}",
                "_cluster_id": int(cluster_id),
                "alarm_date": alarm_date,
                "year": int(alarm_date.year),
                "centroid_lat": round(centroid_lat, 6),
                "centroid_lon": round(centroid_lon, 6),
                "is_peatland": int(peat_ratio >= 0.30),
                "peatland_ratio": round(peat_ratio, 4),
                "peat_depth_class": depth_class,
                "hotspot_count": len(group),
                "max_frp": float(group["frp"].max()),
                "mean_frp": float(group["frp"].mean()),
                "mean_bt": float(group["bt_fire"].mean()),
                "sensor_sources": ", ".join(sorted(group["sensor_source"].unique())),
                "obs_hours": round(obs_hours, 2),
                "status_observasi_72j": (
                    "✅ Lengkap (≥ 72 jam)"
                    if obs_hours >= 72
                    else "⚠️ Parsial (< 72 jam — estimasi awal)"
                ),
            }
        )
    return clustered.reset_index(drop=True), pd.DataFrame(records)


def load_khg(project_root: str | Path):
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise InferenceArtifactError(
            "Modul geopandas diperlukan untuk ekstraksi KHG."
        ) from exc
    path = Path(project_root) / "raw_sources" / "khg" / "khg_kalteng.shp"
    if not path.is_file():
        raise InferenceArtifactError(f"Shapefile KHG lokal tidak ditemukan: {path}")
    khg = gpd.read_file(path)
    if khg.crs is None:
        raise InferenceArtifactError(f"CRS shapefile KHG tidak terdefinisi: {path}")
    khg = khg.to_crs("EPSG:4326")
    names = {str(column).lower(): column for column in khg.columns}
    if "landform" not in names:
        raise InferenceArtifactError("Shapefile KHG harus memiliki kolom landform.")
    khg["depth_cm"] = khg[names["landform"]].map(_depth_cm_from_landform)
    return khg[["depth_cm", "geometry"]]


def initialize_earth_engine(project_root: str | Path):
    try:
        import ee
        from ee.ee_exception import EEException
    except ImportError as exc:
        raise EarthEngineSetupError(
            "Earth Engine API belum tersedia. Instal dependensi earthengine-api."
        ) from exc

    root = Path(project_root)
    env_path = root / "env" / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                match = re.match(r"\s*GEE_PROJECT_ID\s*=\s*(.*?)\s*$", line)
                if match and "GEE_PROJECT_ID" not in os.environ:
                    os.environ["GEE_PROJECT_ID"] = match.group(1).strip("\"'")

    project_id = os.getenv("GEE_PROJECT_ID", "").strip()
    if not project_id:
        raise EarthEngineSetupError(
            f"GEE_PROJECT_ID tidak ditemukan di {env_path} atau environment."
        )
    try:
        ee.Initialize(project=project_id)
    except (EEException, OSError, RuntimeError, ValueError) as exc:
        raise EarthEngineSetupError(
            "Inisialisasi Earth Engine gagal. Pastikan akun lokal sudah "
            "terautentikasi dan memiliki akses ke project GEE."
        ) from exc
    return ee


def _empty_dummy(ee, band_names: Sequence[str], scale_m: int = 1000):
    return (
        ee.Image.constant([0.0] * len(band_names))
        .rename(list(band_names))
        .toFloat()
        .updateMask(ee.Image.constant(0))
        .setDefaultProjection("EPSG:4326", None, scale_m)
    )


def _build_grid(ee, centroid_lat: float, centroid_lon: float):
    import geopandas as gpd
    from shapely.geometry import box

    deg_per_km_lat = 1.0 / 110.574
    deg_per_km_lon = 1.0 / (111.320 * np.cos(np.radians(centroid_lat)))
    half_span_km = GRID_SIDE * CELL_KM / 2.0
    lat_min = centroid_lat - half_span_km * deg_per_km_lat
    lat_max = centroid_lat + half_span_km * deg_per_km_lat
    lon_min = centroid_lon - half_span_km * deg_per_km_lon
    lon_max = centroid_lon + half_span_km * deg_per_km_lon
    dlat = CELL_KM * deg_per_km_lat
    dlon = CELL_KM * deg_per_km_lon
    cells = []
    features = []
    for row in range(GRID_SIDE):
        y1 = lat_max - row * dlat
        y0 = y1 - dlat
        for column in range(GRID_SIDE):
            x0 = lon_min + column * dlon
            x1 = x0 + dlon
            cell_id = row * GRID_SIDE + column
            cells.append(
                {
                    "cell_id": cell_id,
                    "row": row,
                    "col": column,
                    "clat": (y0 + y1) / 2.0,
                    "clon": (x0 + x1) / 2.0,
                    "geometry": box(x0, y0, x1, y1),
                }
            )
            features.append(
                ee.Feature(
                    ee.Geometry.Rectangle([x0, y0, x1, y1]), {"cell_id": cell_id}
                )
            )
    grid_gdf = gpd.GeoDataFrame(cells, crs="EPSG:4326")
    grid_fc = ee.FeatureCollection(features)
    bbox = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])
    return (
        grid_gdf,
        grid_fc,
        bbox,
        np.array([lon_min, lat_min, lon_max, lat_max], dtype=np.float64),
    )


def _get_swir_composite(ee, region, start_date: str, end_date: str):
    dummy = _empty_dummy(ee, ["SWIR", "NIR", "RED"], 60)

    def mask_sentinel(image):
        scl = image.select("SCL")
        valid = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        return (
            image.clip(region)
            .select(["B11", "B8", "B4"], ["SWIR", "NIR", "RED"])
            .multiply(0.0001)
            .toFloat()
            .updateMask(valid)
        )

    def mask_landsat(image):
        qa = image.select("QA_PIXEL")
        valid = (
            qa.bitwiseAnd(1 << 1)
            .eq(0)
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
        )
        return (
            image.clip(region)
            .select(["SR_B6", "SR_B5", "SR_B4"], ["SWIR", "NIR", "RED"])
            .multiply(0.0000275)
            .add(-0.2)
            .toFloat()
            .updateMask(valid)
        )

    sentinel = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 75))
        .map(mask_sentinel)
        .merge(ee.ImageCollection([dummy]))
        .median()
    )
    landsat = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .map(mask_landsat)
        .merge(
            ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .map(mask_landsat)
        )
        .merge(ee.ImageCollection([dummy]))
        .median()
    )
    return sentinel.unmask(landsat).unmask(0.0).clamp(0.0, 1.0).toFloat()


def _download_rgb_pair(ee, image_pre, image_active, bounds):
    lon_min, lat_min, lon_max, lat_max = map(float, bounds)
    scale_x = (lon_max - lon_min) / IMG_SIZE
    scale_y = -(lat_max - lat_min) / IMG_SIZE
    paired = image_pre.rename(["SWIR_pre", "NIR_pre", "RED_pre"]).addBands(
        image_active.rename(["SWIR_act", "NIR_act", "RED_act"])
    )
    raw = ee.data.computePixels(
        {
            "expression": paired,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": IMG_SIZE, "height": IMG_SIZE},
                "affineTransform": {
                    "scaleX": scale_x,
                    "shearX": 0,
                    "translateX": lon_min,
                    "shearY": 0,
                    "scaleY": scale_y,
                    "translateY": lat_max,
                },
                "crsCode": "EPSG:4326",
            },
        }
    )
    pre = np.stack([raw[name] for name in ("SWIR_pre", "NIR_pre", "RED_pre")], axis=-1)
    active = np.stack(
        [raw[name] for name in ("SWIR_act", "NIR_act", "RED_act")], axis=-1
    )
    return np.nan_to_num(
        np.stack([pre, active]).astype(np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )


def _clear_observation_mask(
    ee, geometry, start_date: str, end_date: str, output_band: str
):
    sentinel = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
    )
    cloud_score = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
    )
    sentinel_valid = sentinel.linkCollection(cloud_score, ["cs_cdf"]).map(
        lambda image: image.select("cs_cdf").gte(0.60).toUint8().rename(output_band)
    )

    def landsat_valid(image):
        qa = image.select("QA_PIXEL")
        return (
            qa.bitwiseAnd(1 << 1)
            .eq(0)
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
            .toUint8()
            .rename(output_band)
        )

    empty = ee.ImageCollection([ee.Image.constant(0).toUint8().rename(output_band)])
    landsat_8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
        .map(landsat_valid)
    )
    landsat_9 = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
        .map(landsat_valid)
    )
    return (
        empty.merge(sentinel_valid)
        .merge(landsat_8)
        .merge(landsat_9)
        .max()
        .unmask(0)
        .toUint8()
        .rename(output_band)
    )


def _download_aux_masks(
    ee, bounds, pre_start: str, alarm_day: str, active_end: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import requests
    from scipy.ndimage import zoom

    height = width = IMG_SIZE
    geometry = ee.Geometry.Rectangle(
        list(map(float, bounds)), proj="EPSG:4326", geodesic=False
    )
    valid_pre = _clear_observation_mask(ee, geometry, pre_start, alarm_day, "VALID_PRE")
    valid_active = _clear_observation_mask(
        ee, geometry, alarm_day, active_end, "VALID_ACT"
    )
    jrc = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("occurrence")
        .unmask(0)
        .toUint8()
        .rename("JRC")
    )
    land = (
        ee.Image()
        .byte()
        .paint(ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017"), 1)
        .unmask(0)
        .toUint8()
        .rename("LAND")
    )
    auxiliary = ee.Image.cat([valid_pre, valid_active, jrc, land]).clip(geometry)
    url = auxiliary.getDownloadURL(
        {
            "format": "NPY",
            "region": geometry,
            "dimensions": f"{width}x{height}",
            "crs": "EPSG:4326",
        }
    )
    response = requests.get(url, timeout=90)
    if not response.ok:
        raise RuntimeError(f"GEE HTTP {response.status_code}: {response.text[:300]}")
    raw = np.load(io.BytesIO(response.content), allow_pickle=False)

    def get_band(name: str) -> np.ndarray:
        image = raw[name].astype(np.float32)
        if image.shape != (height, width):
            image = zoom(
                image,
                (height / image.shape[0], width / image.shape[1]),
                order=0,
            )
        return np.nan_to_num(image, nan=0.0)

    valid = np.stack([get_band("VALID_PRE") > 0.5, get_band("VALID_ACT") > 0.5])
    water = np.clip(np.rint(get_band("JRC")), 0, 100).astype(np.uint8)
    land_mask = (get_band("LAND") > 0.5).astype(np.uint8)
    return valid.astype(np.uint8), water, land_mask


def _build_static_baseline(ee, bbox, start_date: str, alarm_day: str):
    dummy_dem = _empty_dummy(ee, ["DSM"], 60)
    dem = (
        ee.ImageCollection("JAXA/ALOS/AW3D30/V3_2")
        .filterBounds(bbox)
        .select(["DSM"])
        .map(lambda image: image.toFloat())
        .merge(ee.ImageCollection([dummy_dem]))
        .mosaic()
        .clip(bbox)
        .setDefaultProjection("EPSG:4326", None, 30)
    )
    terrain = (
        ee.Terrain.products(dem)
        .select(["DSM", "slope", "aspect"], ["elev_m", "slope_deg", "aspect_deg"])
        .toFloat()
    )
    dummy_lst = _empty_dummy(ee, ["night_lst_k"], 1000)

    def prepare_lst(image):
        return (
            image.clip(bbox)
            .multiply(0.02)
            .updateMask(image.gt(0))
            .rename("night_lst_k")
            .toFloat()
            .reproject(crs="EPSG:4326", scale=1000)
        )

    nighttime = (
        ee.ImageCollection("MODIS/061/MOD11A1")
        .filterBounds(bbox)
        .select("LST_Night_1km")
        .merge(
            ee.ImageCollection("MODIS/061/MYD11A1")
            .filterBounds(bbox)
            .select("LST_Night_1km")
        )
        .map(prepare_lst)
    )
    base_lst = (
        nighttime.filterDate(start_date, alarm_day)
        .merge(ee.ImageCollection([dummy_lst]))
        .median()
        .unmask(296.5)
        .toFloat()
    )
    dummy_sar = _empty_dummy(ee, ["sar_vv", "sar_vh"], 100)
    sar = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(bbox)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"], ["sar_vv", "sar_vh"])
        .map(lambda image: image.clip(bbox).toFloat())
    )
    sar_default = (
        ee.Image.constant([-10.0, -16.0]).rename(["sar_vv", "sar_vh"]).toFloat()
    )
    base_sar = (
        sar.filterDate(start_date, alarm_day)
        .merge(ee.ImageCollection([dummy_sar]))
        .median()
        .unmask(sar_default)
        .toFloat()
    )
    static = terrain.addBands(
        base_lst.addBands(base_sar).rename(
            ["base_night_lst_k", "base_sar_vv", "base_sar_vh"]
        )
    )
    return static, nighttime, base_lst, sar, base_sar


def _extract_peat_grid(grid_gdf, khg):
    import geopandas as gpd
    from shapely.geometry import box

    fractions = np.zeros(GRID_SIDE * GRID_SIDE, dtype=np.float32)
    depths = np.zeros(GRID_SIDE * GRID_SIDE, dtype=np.float32)
    bbox = box(*grid_gdf.total_bounds)
    subset = khg[khg.intersects(bbox)].copy()
    if subset.empty:
        return fractions, depths
    grid_m = grid_gdf.to_crs("EPSG:32749")
    khg_m = subset.to_crs("EPSG:32749")
    intersection = gpd.overlay(
        grid_m[["cell_id", "geometry"]],
        khg_m[["depth_cm", "geometry"]],
        how="intersection",
    )
    if intersection.empty:
        return fractions, depths
    intersection["area_m2"] = intersection.geometry.area
    intersection["weighted_depth"] = intersection["area_m2"] * intersection["depth_cm"]
    aggregate = intersection.groupby("cell_id", as_index=False).agg(
        total_area=("area_m2", "sum"),
        sum_weighted_depth=("weighted_depth", "sum"),
    )
    cell_area = (CELL_KM * 1000.0) ** 2
    for _, row in aggregate.iterrows():
        cell_id = int(row["cell_id"])
        area = float(row["total_area"])
        fractions[cell_id] = min(1.0, area / cell_area)
        depths[cell_id] = float(row["sum_weighted_depth"]) / max(area, 1.0)
    return fractions, depths


def _extract_firms_grid(grid_gdf, event_points: pd.DataFrame, alarm_date):
    import geopandas as gpd

    values = np.zeros((GRID_SIDE * GRID_SIDE, 4, L_IN), dtype=np.float32)
    alarm_date = pd.to_datetime(alarm_date, utc=True)
    end_date = alarm_date + pd.Timedelta(hours=DT_HOURS * L_IN)
    bounds = grid_gdf.total_bounds
    subset = event_points[
        event_points["timestamp"].between(alarm_date, end_date, inclusive="left")
        & event_points["longitude"].between(bounds[0] - 0.1, bounds[2] + 0.1)
        & event_points["latitude"].between(bounds[1] - 0.1, bounds[3] + 0.1)
    ].copy()
    if subset.empty:
        return values
    centers_lat = grid_gdf["clat"].to_numpy()[:, None]
    centers_lon = grid_gdf["clon"].to_numpy()[:, None]
    for step in range(L_IN):
        start = alarm_date + pd.Timedelta(hours=step * DT_HOURS)
        end = start + pd.Timedelta(hours=DT_HOURS)
        window = subset[subset["timestamp"].between(start, end, inclusive="left")]
        if window.empty:
            continue
        latitudes = window["latitude"].to_numpy()[None, :]
        longitudes = window["longitude"].to_numpy()[None, :]
        frp = window["frp"].clip(lower=1.0).to_numpy()[None, :]
        dlat = (centers_lat - latitudes) * 110.574
        dlon = (centers_lon - longitudes) * (111.320 * np.cos(np.deg2rad(centers_lat)))
        distance = np.sqrt(dlat**2 + dlon**2) + 0.5
        values[:, 3, step] = np.sum(frp / (distance**2), axis=1)
        points = window.reset_index(drop=True).copy()
        points["_firms_point_id"] = np.arange(len(points), dtype=np.int64)
        points_gdf = gpd.GeoDataFrame(
            points,
            geometry=gpd.points_from_xy(points["longitude"], points["latitude"]),
            crs="EPSG:4326",
        )
        joined = gpd.sjoin(
            points_gdf,
            grid_gdf[["cell_id", "geometry"]],
            how="inner",
            predicate="intersects",
        )
        if not joined.empty:
            joined = joined.sort_values(
                ["_firms_point_id", "cell_id"], kind="stable"
            ).drop_duplicates("_firms_point_id", keep="first")
        if not joined.empty:
            grouped = joined.groupby("cell_id").agg(
                count=("frp", "count"),
                max_frp=("frp", "max"),
                mean_bt=("bt_fire", "mean"),
            )
            for cell_id, row in grouped.iterrows():
                values[int(cell_id), 0, step] = row["count"]
                values[int(cell_id), 1, step] = row["max_frp"]
                values[int(cell_id), 2, step] = row["mean_bt"]
    return values


def _extract_full_grid_tensor(
    ee, row, grid_gdf, grid_fc, bbox, khg, event_points
) -> np.ndarray:
    alarm = pd.to_datetime(row["alarm_date"], utc=True)
    pre_start = (alarm - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    alarm_day = alarm.strftime("%Y-%m-%d")
    firms = _extract_firms_grid(grid_gdf, event_points, alarm)
    peat_fraction, peat_depth = _extract_peat_grid(grid_gdf, khg)
    static, nighttime, base_lst, sar, base_sar = _build_static_baseline(
        ee, bbox, pre_start, alarm_day
    )
    era5 = (
        ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
        .filterBounds(bbox)
        .map(lambda image: image.toFloat())
    )
    state_bands = [
        "temperature_2m",
        "dewpoint_temperature_2m",
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
        "volumetric_soil_water_layer_1",
        "volumetric_soil_water_layer_2",
        "volumetric_soil_water_layer_3",
    ]
    flux_bands = ["total_precipitation_hourly", "surface_runoff_hourly"]
    dummy_state = _empty_dummy(ee, state_bands, 9000)
    dummy_flux = _empty_dummy(ee, flux_bands, 9000)
    smap = (
        ee.ImageCollection("NASA/SMAP/SPL4SMGP/008")
        .filterBounds(bbox)
        .select(["sm_surface", "sm_rootzone"], ["smap_sm_surface", "smap_sm_rootzone"])
        .map(lambda image: image.toFloat())
    )
    dummy_smap = _empty_dummy(ee, ["smap_sm_surface", "smap_sm_rootzone"], 9000)
    carbon_monoxide = (
        ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CO")
        .filterBounds(bbox)
        .select(["CO_column_number_density"], ["tropomi_co"])
        .map(lambda image: image.toFloat())
    )
    dummy_co = _empty_dummy(ee, ["tropomi_co"], 5000)
    step_bands = [
        "night_lst_k",
        *state_bands[:4],
        *flux_bands,
        *state_bands[4:],
        "smap_sm_surface",
        "smap_sm_rootzone",
        "sar_vv",
        "sar_vh",
        "tropomi_co",
    ]
    full_stack = static
    all_names = [
        "elev_m",
        "slope_deg",
        "aspect_deg",
        "base_night_lst_k",
        "base_sar_vv",
        "base_sar_vh",
    ]
    for step in range(L_IN):
        start = alarm + pd.Timedelta(hours=step * DT_HOURS)
        end = start + pd.Timedelta(hours=DT_HOURS)
        day_start = start.strftime("%Y-%m-%d")
        day_end = (start + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        sar_start = (start - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
        sar_end = (start + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
        lst_step = (
            nighttime.filterDate(day_start, day_end)
            .merge(ee.ImageCollection([_empty_dummy(ee, ["night_lst_k"], 1000)]))
            .mean()
            .unmask(base_lst)
            .toFloat()
        )
        era_state = (
            era5.filterDate(
                start.strftime("%Y-%m-%dT%H:%M:%S"), end.strftime("%Y-%m-%dT%H:%M:%S")
            )
            .select(state_bands)
            .merge(ee.ImageCollection([dummy_state]))
            .mean()
            .toFloat()
        )
        era_flux = (
            era5.filterDate(
                start.strftime("%Y-%m-%dT%H:%M:%S"), end.strftime("%Y-%m-%dT%H:%M:%S")
            )
            .select(flux_bands)
            .merge(ee.ImageCollection([dummy_flux]))
            .sum()
            .toFloat()
        )
        smap_step = (
            smap.filterDate(
                start.strftime("%Y-%m-%dT%H:%M:%S"),
                end.strftime("%Y-%m-%dT%H:%M:%S"),
            )
            .merge(ee.ImageCollection([dummy_smap]))
            .mean()
            .toFloat()
        )
        sar_step = (
            sar.filterDate(sar_start, sar_end)
            .merge(ee.ImageCollection([_empty_dummy(ee, ["sar_vv", "sar_vh"], 100)]))
            .median()
            .unmask(base_sar)
            .toFloat()
        )
        co_step = (
            carbon_monoxide.filterDate(day_start, day_end)
            .merge(ee.ImageCollection([dummy_co]))
            .mean()
            .toFloat()
        )
        names = [f"{band}_t{step}" for band in step_bands]
        image = (
            lst_step.addBands(era_state)
            .addBands(era_flux)
            .addBands(smap_step)
            .addBands(sar_step)
            .addBands(co_step)
            .rename(names)
        )
        full_stack = full_stack.addBands(image)
        all_names.extend(names)
    result = full_stack.reduceRegions(
        collection=grid_fc,
        reducer=ee.Reducer.mean(),
        crs="EPSG:4326",
        scale=500,
        tileScale=2,
    ).getInfo()
    raw = np.full((GRID_SIDE * GRID_SIDE, len(all_names)), np.nan, dtype=np.float32)
    name_to_column = {name: index for index, name in enumerate(all_names)}
    for feature in result.get("features", []):
        properties = feature.get("properties", {})
        cell_id = int(properties["cell_id"])
        for name, column in name_to_column.items():
            value = properties.get(name)
            if value is not None:
                raw[cell_id, column] = float(value)

    tensor = np.zeros(
        (GRID_SIDE * GRID_SIDE, len(ENV_FEATURE_NAMES), L_IN), dtype=np.float32
    )
    tensor[:, 0:4, :] = firms
    tensor[:, 20:23, :] = np.nan_to_num(raw[:, 0:3], nan=0.0)[:, :, None]
    tensor[:, 23, :] = peat_fraction[:, None]
    tensor[:, 24, :] = peat_depth[:, None]
    base_lst_values = np.where(np.isnan(raw[:, 3]), 296.5, raw[:, 3])
    base_sar_vv = np.where(np.isnan(raw[:, 4]), -10.0, raw[:, 4])
    base_sar_vh = np.where(np.isnan(raw[:, 5]), -16.0, raw[:, 5])
    for step in range(L_IN):
        values = raw[:, 6 + step * 15 : 6 + (step + 1) * 15]
        lst_values = np.where(np.isnan(values[:, 0]), base_lst_values, values[:, 0])
        tensor[:, 4, step] = lst_values
        tensor[:, 5, step] = lst_values - base_lst_values
        defaults = [301.0, 295.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.28, 0.32, 0.25, 0.30]
        for offset, fallback in enumerate(defaults, start=1):
            tensor[:, 5 + offset, step] = np.nan_to_num(values[:, offset], nan=fallback)
        tensor[:, 17, step] = np.where(
            np.isnan(values[:, 12]), base_sar_vv, values[:, 12]
        )
        tensor[:, 18, step] = np.where(
            np.isnan(values[:, 13]), base_sar_vh, values[:, 13]
        )
        tensor[:, 19, step] = np.nan_to_num(values[:, 14], nan=0.035)
    return np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


def _persist_spatial_inputs(
    event_row,
    event_points: pd.DataFrame,
    project_root: Path,
    artifacts_dir: Path,
    ee,
) -> np.ndarray:
    khg = load_khg(project_root)
    alarm = pd.to_datetime(event_row["alarm_date"], utc=True)
    pre_start = (alarm - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    alarm_day = alarm.strftime("%Y-%m-%d")
    active_end = (alarm + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    grid_gdf, grid_fc, bbox, bounds = _build_grid(
        ee, float(event_row["centroid_lat"]), float(event_row["centroid_lon"])
    )
    composites = _download_rgb_pair(
        ee,
        _get_swir_composite(ee, bbox, pre_start, alarm_day),
        _get_swir_composite(ee, bbox, alarm_day, active_end),
        bounds,
    )
    valid_qa, jrc_water, land_mask = _download_aux_masks(
        ee, bounds, pre_start, alarm_day, active_end
    )
    valid_mask = (valid_qa & (np.abs(composites).sum(axis=-1) > 1e-4)).astype(np.uint8)
    grid_tensor = _extract_full_grid_tensor(
        ee, event_row, grid_gdf, grid_fc, bbox, khg, event_points
    )
    event_id = str(event_row["event_id"])
    composites_dir = artifacts_dir / "swir_nir_red_composites"
    grid_dir = artifacts_dir / "base_grid_env"
    composites_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        composites_dir / f"{event_id}.npz",
        composites=composites,
        valid_mask=valid_mask,
        jrc_water=jrc_water,
        land_mask=land_mask,
        timestamps=np.array([pre_start, alarm_day], dtype="U32"),
        bounds=bounds,
        channels=np.array(["SWIR", "NIR", "RED"], dtype="U8"),
    )
    np.savez_compressed(
        grid_dir / f"{event_id}.npz",
        grid_tensor=grid_tensor,
        feature_names=np.array(ENV_FEATURE_NAMES, dtype="U32"),
        cell_coords=grid_gdf[["cell_id", "row", "col", "clat", "clon"]].values,
        alarm_date=str(event_row["alarm_date"]),
    )
    return grid_tensor


class SegEarthOV3Segmenter:
    """Notebook-compatible cloud-, water-, and land-aware six-class segmenter."""

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -15.0, 15.0)))

    @staticmethod
    def _norm_rgb(array: np.ndarray) -> np.ndarray:
        output = np.nan_to_num(array.astype(np.float32), nan=0.0)
        if output.max(initial=0.0) > 1.5:
            output = output / (output.max() + 1e-6)
        return np.clip(output, 0.0, 1.0)

    def predict_mask(
        self,
        image_active: np.ndarray,
        image_pre: np.ndarray | None = None,
        valid_active: np.ndarray | None = None,
        valid_pre: np.ndarray | None = None,
        jrc_water: np.ndarray | None = None,
        land_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        from scipy.ndimage import label, uniform_filter

        image = self._norm_rgb(image_active)
        height, width, _ = image.shape
        nonzero_active = image.sum(axis=-1) > 1e-4
        observed_active = (
            (valid_active > 0) & nonzero_active
            if valid_active is not None
            else nonzero_active
        )
        if image_pre is not None:
            pre = self._norm_rgb(image_pre)
            nonzero_pre = pre.sum(axis=-1) > 1e-4
            observed_pre = (
                (valid_pre > 0) & nonzero_pre if valid_pre is not None else nonzero_pre
            )
            clean = np.where(
                observed_active[..., None],
                image,
                np.where(observed_pre[..., None], pre, 0.0),
            )
            observed_any = observed_active | observed_pre
            both_clear = observed_active & observed_pre
            delta_swir = np.where(
                both_clear,
                np.clip(image[..., 0] - pre[..., 0], -0.5, 0.5),
                0.0,
            )
        else:
            clean = np.where(observed_active[..., None], image, 0.0)
            observed_any = observed_active
            delta_swir = np.zeros((height, width), dtype=np.float32)

        if land_mask is not None:
            is_land = land_mask > 0
        else:
            dark_water = (clean[..., 0] < 0.08) & (clean[..., 1] < 0.08) & observed_any
            labels, component_count = label(dark_water)
            is_land = np.ones((height, width), dtype=bool)
            for component_id in range(1, component_count + 1):
                component = labels == component_id
                touches_border = (
                    component[0].any()
                    or component[-1].any()
                    or component[:, 0].any()
                    or component[:, -1].any()
                )
                if touches_border and component.mean() > 0.12:
                    is_land[component] = False

        land_valid = is_land & observed_any
        invalid_or_sea = ~land_valid
        swir, nir, red = clean[..., 0], clean[..., 1], clean[..., 2]
        nbr = (nir - swir) / (nir + swir + 1e-5)
        ndvi = (nir - red) / (nir + red + 1e-5)
        ndwi = (red - swir) / (red + swir + 1e-5)
        p_fire = (
            self._sigmoid((swir - 0.68) * 14.0)
            * self._sigmoid((red - 0.42) * 8.0)
            * observed_active.astype(np.float32)
        )
        p_scar = self._sigmoid((-nbr - 0.02 + 1.5 * delta_swir) * 8.0) * self._sigmoid(
            (swir - 0.22) * 6.0
        )
        p_forest = self._sigmoid((ndvi - 0.35) * 8.0) * self._sigmoid(
            (nbr - 0.12) * 6.0
        )
        p_shrub = self._sigmoid((ndvi - 0.05) * 6.0) * self._sigmoid(
            (0.40 - ndvi) * 6.0
        )
        p_water = self._sigmoid((ndwi - 0.10) * 10.0) * self._sigmoid(
            (0.14 - nir) * 12.0
        )
        if jrc_water is not None:
            p_canal = np.maximum(
                p_water, np.clip(jrc_water.astype(np.float32) / 50.0, 0.0, 1.0)
            ) * (1.0 - 0.7 * p_scar)
        else:
            p_canal = p_water * (1.0 - 0.7 * p_scar)
        semantic = np.stack([p_fire, p_scar, p_forest, p_shrub, p_canal], axis=0)
        semantic = (
            np.clip(semantic, 0.0, 1.0) * land_valid.astype(np.float32)[None, :, :]
        )
        instance = np.zeros_like(semantic)
        for class_id in range(5):
            local_mean = uniform_filter(semantic[class_id], size=5)
            edge_boost = np.clip(
                semantic[class_id] + 0.6 * (semantic[class_id] - local_mean),
                0.0,
                1.0,
            )
            instance[class_id] = self._sigmoid((edge_boost - 0.48) * 10.0) * (
                semantic[class_id] > 0.25
            )
        fused = np.maximum(semantic, instance)
        if land_valid.any():
            presence = np.array(
                [
                    1.0
                    if np.percentile(fused[class_id][land_valid], 98) > 0.35
                    else 0.15
                    for class_id in range(5)
                ],
                dtype=np.float32,
            )[:, None, None]
        else:
            presence = np.ones((5, 1, 1), dtype=np.float32)
        land_final = fused * presence * land_valid.astype(np.float32)[None, :, :]
        probabilities = np.concatenate(
            [land_final, invalid_or_sea.astype(np.float32)[None, :, :]], axis=0
        )
        mask = np.argmax(probabilities, axis=0).astype(np.uint8)
        return mask, probabilities, observed_active, is_land


def _build_st_transformer(torch):
    from torch import nn
    from torch.nn import functional

    class SparseMultiHeadSelfAttention(nn.Module):
        def __init__(self, d_model, n_heads, sparsity_q=0.80, dropout=0.1):
            super().__init__()
            if d_model % n_heads:
                raise ValueError("d_model must be divisible by n_heads.")
            self.n_heads = n_heads
            self.d_k = d_model // n_heads
            self.sparsity_q = sparsity_q
            self.W_q = nn.Linear(d_model, d_model)
            self.W_k = nn.Linear(d_model, d_model)
            self.W_v = nn.Linear(d_model, d_model)
            self.W_o = nn.Linear(d_model, d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, values, key_reliability=None):
            batch, count, dims = values.shape
            query = (
                self.W_q(values)
                .view(batch, count, self.n_heads, self.d_k)
                .transpose(1, 2)
            )
            key = (
                self.W_k(values)
                .view(batch, count, self.n_heads, self.d_k)
                .transpose(1, 2)
            )
            value = (
                self.W_v(values)
                .view(batch, count, self.n_heads, self.d_k)
                .transpose(1, 2)
            )
            scores = torch.matmul(query, key.transpose(-2, -1)) / (self.d_k**0.5)
            if key_reliability is not None:
                scores = scores + torch.log(
                    key_reliability.clamp(min=1e-3)[:, None, None, :]
                )
            threshold = torch.quantile(scores, self.sparsity_q, dim=-1, keepdim=True)
            sparse_scores = torch.where(
                scores >= threshold, scores, torch.full_like(scores, -1e4)
            )
            attention = functional.softmax(sparse_scores, dim=-1)
            output = torch.matmul(self.dropout(attention), value)
            output = output.transpose(1, 2).contiguous().view(batch, count, dims)
            return self.W_o(output), attention

    class STTransformer(nn.Module):
        def __init__(
            self,
            n_s,
            n_v,
            l_in,
            d_model=64,
            n_heads=4,
            n_layers=2,
            latent_dim=12,
        ):
            super().__init__()
            self.n_s, self.l_in, self.d_model = n_s, l_in, d_model
            self.emb_v = nn.Linear(n_v, d_model)
            self.emb_t = nn.Parameter(torch.randn(1, 1, l_in, d_model) * 0.02)
            self.emb_s_corr = nn.Linear(n_s, d_model)
            self.emb_s_pos = nn.Parameter(torch.randn(1, n_s, d_model) * 0.02)
            self.temporal_pool = nn.GRU(d_model, d_model, batch_first=True)
            self.attn_layers = nn.ModuleList(
                [
                    SparseMultiHeadSelfAttention(d_model, n_heads, 0.80)
                    for _ in range(n_layers)
                ]
            )
            self.norms1 = nn.ModuleList(
                [nn.LayerNorm(d_model) for _ in range(n_layers)]
            )
            self.ffns = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_model, d_model * 2),
                        nn.GELU(),
                        nn.Dropout(0.1),
                        nn.Linear(d_model * 2, d_model),
                    )
                    for _ in range(n_layers)
                ]
            )
            self.norms2 = nn.ModuleList(
                [nn.LayerNorm(d_model) for _ in range(n_layers)]
            )
            self.latent_proj = nn.Linear(d_model, latent_dim)
            self.aux_head = nn.Linear(d_model, 1)

        def forward(self, values):
            batch, n_spatial, _, length = values.shape
            valid_ratio = values[:, :, -2, :].mean(dim=-1).clamp(0.0, 1.0)
            land_ratio = values[:, :, -1, :].mean(dim=-1).clamp(0.0, 1.0)
            reliability = land_ratio * (0.25 + 0.75 * valid_ratio)
            values_t = values.permute(0, 1, 3, 2)
            hidden = self.emb_v(values_t) + self.emb_t[:, :, :length, :]
            temporal, _ = self.temporal_pool(
                hidden.reshape(batch * n_spatial, length, self.d_model)
            )
            nodes = temporal[:, -1, :].view(batch, n_spatial, self.d_model)
            flat = values.reshape(batch, n_spatial, -1)
            normalized = functional.normalize(
                flat - flat.mean(dim=-1, keepdim=True), dim=-1
            )
            correlation = torch.bmm(normalized, normalized.transpose(1, 2))
            hidden = nodes + self.emb_s_corr(correlation) + self.emb_s_pos
            last_attention = None
            for attention_layer, norm1, ffn, norm2 in zip(
                self.attn_layers, self.norms1, self.ffns, self.norms2
            ):
                attended, last_attention = attention_layer(hidden, reliability)
                hidden = norm1(hidden + attended)
                hidden = norm2(hidden + ffn(hidden))
            pooled = (hidden * reliability.unsqueeze(-1)).sum(dim=1) / (
                reliability.sum(dim=1, keepdim=True) + 1e-6
            )
            latent = self.latent_proj(pooled)
            burned = torch.sigmoid(self.aux_head(hidden)).squeeze(-1)
            burned = burned * (land_ratio > 0.05).float()
            weights = reliability.unsqueeze(-1) / (
                reliability.sum(dim=1, keepdim=True).unsqueeze(-1) + 1e-6
            )
            pooled = (hidden * weights).sum(dim=1)
            latent = self.latent_proj(pooled)
            return burned, latent, last_attention

    return STTransformer


def load_local_inference_models(artifacts_dir: str | Path) -> dict[str, Any]:
    models_dir = Path(artifacts_dir) / "models"
    feature_path = models_dir / "selected_features_vif.json"
    transformer_path = models_dir / "st_transformer.pt"
    xgb_path = models_dir / "xgb_asymmetric_final.json"
    missing = [
        path.name
        for path in (feature_path, transformer_path, xgb_path)
        if not path.is_file()
    ]
    if missing:
        raise InferenceArtifactError(
            f"Artefak model lokal tidak lengkap di {models_dir}: {', '.join(missing)}."
        )
    try:
        import torch
        import xgboost as xgb
        from xgboost.core import XGBoostError
    except ImportError as exc:
        raise InferenceArtifactError(
            "Inferensi model memerlukan torch dan xgboost dari env/requirements.txt."
        ) from exc

    with feature_path.open(encoding="utf-8") as file:
        feature_meta = json.load(file)
    selected_features = feature_meta.get("selected_features")
    if not isinstance(selected_features, list) or not selected_features:
        raise InferenceArtifactError(
            f"Daftar selected_features tidak valid di {feature_path}."
        )
    try:
        checkpoint = torch.load(
            transformer_path, map_location="cpu", weights_only=False
        )
        transformer_class = _build_st_transformer(torch)
        transformer = transformer_class(**checkpoint["config"])
        transformer.load_state_dict(checkpoint["model_state"])
        transformer.eval()
        booster = xgb.XGBRegressor()
        booster.load_model(str(xgb_path))
    except (KeyError, OSError, RuntimeError, ValueError, XGBoostError) as exc:
        raise InferenceArtifactError(
            f"Gagal memuat checkpoint lokal dari {models_dir}: {exc}"
        ) from exc

    mean = checkpoint["mean"]
    std = checkpoint["std"]
    if getattr(mean, "ndim", 0) == 4:
        mean = mean[0]
    if getattr(std, "ndim", 0) == 4:
        std = std[0]
    return {
        "torch": torch,
        "transformer": transformer,
        "mean": np.asarray(mean, dtype=np.float32),
        "std": np.asarray(std, dtype=np.float32),
        "xgb": booster,
        "selected_features": [str(feature) for feature in selected_features],
    }


def _extract_geom_and_grid(
    event_row,
    grid_tensor: np.ndarray,
    artifacts_dir: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    from scipy.ndimage import distance_transform_edt, label

    event_id = str(event_row["event_id"])
    swir_path = artifacts_dir / "swir_nir_red_composites" / f"{event_id}.npz"
    with np.load(swir_path, allow_pickle=True) as composites_file:
        composites = composites_file["composites"]
        valid = (
            composites_file["valid_mask"] if "valid_mask" in composites_file else None
        )
        jrc = composites_file["jrc_water"] if "jrc_water" in composites_file else None
        land = composites_file["land_mask"] if "land_mask" in composites_file else None
    if composites.ndim == 4 and composites.shape[0] >= 2:
        image_pre, image_active = composites[0], composites[1]
        valid_pre = valid[0] if valid is not None else None
        valid_active = valid[1] if valid is not None else None
    else:
        image_pre = None
        image_active = composites[0] if composites.ndim == 4 else composites
        valid_pre = None
        valid_active = valid[0] if valid is not None else None

    mask, _, observed, is_land = SegEarthOV3Segmenter().predict_mask(
        image_active,
        image_pre,
        valid_active,
        valid_pre,
        jrc,
        land,
    )
    seg_dir = artifacts_dir / "seg_masks"
    st_dirs = [
        artifacts_dir / "st_inputs",
        artifacts_dir / "st_input_tensor",
    ]
    seg_dir.mkdir(parents=True, exist_ok=True)
    for st_dir in st_dirs:
        st_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        seg_dir / f"{event_id}.npz",
        mask=mask,
        obs_act=observed.astype(np.uint8),
        is_land=is_land.astype(np.uint8),
    )

    height, width = mask.shape
    pixel_km = 30.0 / float(height)
    pixel_area_km2 = pixel_km**2
    fire = (mask == 0) | (mask == 1)
    fuel = (mask == 2) | (mask == 3)
    firebreak = mask == 4
    land_ratio = float(is_land.mean())
    valid_ratio = float(observed[is_land].mean()) if is_land.any() else 0.0
    area = float(fire.sum() * pixel_area_km2)
    if fire.any():
        padded = np.pad(fire, 1, mode="constant", constant_values=False)
        edges = (
            (fire != padded[:-2, 1:-1]).astype(int)
            + (fire != padded[2:, 1:-1]).astype(int)
            + (fire != padded[1:-1, :-2]).astype(int)
            + (fire != padded[1:-1, 2:]).astype(int)
        )
        perimeter = float((edges[fire] > 0).sum() * pixel_km)
    else:
        perimeter = 0.0
    labeled_fuel, component_count = label(fuel)
    if component_count:
        counts = np.bincount(labeled_fuel.ravel())[1:]
        fuel_continuity = float(counts.max() / (is_land.sum() + 1e-6))
    else:
        fuel_continuity = 0.0
    if firebreak.any():
        distance = distance_transform_edt(~firebreak) * pixel_km
        distance_to_firebreak = (
            float(distance[fire].min())
            if fire.any()
            else float(distance[height // 2, width // 2])
        )
    else:
        distance = np.full((height, width), 15.0, dtype=np.float32)
        distance_to_firebreak = 15.0

    cell_height, cell_width = height // GRID_SIDE, width // GRID_SIDE
    base_seg = np.zeros((GRID_SIDE * GRID_SIDE, 6), dtype=np.float32)
    valid_cells = np.zeros(GRID_SIDE * GRID_SIDE, dtype=np.float32)
    land_cells = np.zeros(GRID_SIDE * GRID_SIDE, dtype=np.float32)
    for row in range(GRID_SIDE):
        for column in range(GRID_SIDE):
            index = row * GRID_SIDE + column
            slices = (
                slice(row * cell_height, (row + 1) * cell_height),
                slice(column * cell_width, (column + 1) * cell_width),
            )
            patch = mask[slices]
            for class_id in range(6):
                base_seg[index, class_id] = (patch == class_id).mean()
            valid_cells[index] = observed[slices].mean()
            land_cells[index] = is_land[slices].mean()
    env = np.nan_to_num(grid_tensor.astype(np.float32), nan=0.0)
    fire_cells = (base_seg[:, 0] + base_seg[:, 1]) > 0.01
    peat_fraction = env[:, 23, 0]
    peat_depth = env[:, 24, 0]
    peat_overlap = float(
        peat_fraction[fire_cells].mean() if fire_cells.any() else peat_fraction.mean()
    )
    peat_depth_mean = float(
        peat_depth[fire_cells].mean() if fire_cells.any() else peat_depth.mean()
    )
    peat_depth_max = float(
        peat_depth[fire_cells].max() if fire_cells.any() else peat_depth.max()
    )
    idx_frp, idx_idwfi, idx_lst, idx_swvl3, idx_smap_root = 1, 3, 5, 14, 16
    seg_time = np.zeros((len(env), 6, L_IN), dtype=np.float32)
    current = base_seg.copy()
    active_land = (land_cells > 0.05).astype(np.float32)
    for step in range(L_IN):
        frp = env[:, idx_frp, step]
        idwfi = env[:, idx_idwfi, step]
        lst_anomaly = env[:, idx_lst, step]
        moisture = 0.5 * (env[:, idx_swvl3, step] + env[:, idx_smap_root, step])
        thermal = 0.5 * frp + 0.5 * idwfi
        hot_signal = (
            np.clip(thermal / (np.percentile(thermal, 95) + 1e-3), 0.0, 1.0)
            * active_land
        )
        dry_peat = peat_fraction * (moisture < 0.45).astype(np.float32) * active_land
        smolder = dry_peat * np.clip((lst_anomaly - 1.0) / 4.0, 0.0, 1.0)
        burn_increment = 0.08 * hot_signal + 0.05 * smolder
        vegetation = current[:, 2] + current[:, 3]
        delta = np.minimum(burn_increment, vegetation)
        forest_ratio = current[:, 2] / (vegetation + 1e-6)
        current[:, 2] = np.clip(current[:, 2] - delta * forest_ratio, 0.0, 1.0)
        current[:, 3] = np.clip(current[:, 3] - delta * (1.0 - forest_ratio), 0.0, 1.0)
        current[:, 1] = np.clip(current[:, 1] + delta, 0.0, 1.0)
        current[:, 0] = np.clip(hot_signal * 0.5 * active_land, 0.0, 1.0)
        seg_time[:, :, step] = current
    st_tensor = np.concatenate(
        [
            env,
            seg_time,
            np.repeat(valid_cells[:, None, None], L_IN, axis=2),
            np.repeat(land_cells[:, None, None], L_IN, axis=2),
        ],
        axis=1,
    )
    channels = (
        ENV_FEATURE_NAMES
        + [f"seg_cls_{class_id}" for class_id in range(6)]
        + ["cell_valid_ratio", "cell_land_ratio"]
    )
    for st_dir in st_dirs:
        np.savez_compressed(
            st_dir / f"{event_id}.npz",
            st_tensor=st_tensor,
            channel_names=np.array(channels, dtype="U32"),
        )
    summary = {}
    for index, name in enumerate(ENV_FEATURE_NAMES):
        values = env[:, index, :]
        summary[f"env_{name}_mean"] = float(values.mean())
        summary[f"env_{name}_max"] = float(values.max())
        summary[f"env_{name}_trend"] = float(values[:, -1].mean() - values[:, 0].mean())
    geometry_features = {
        "A_0_km2": area,
        "P_0_km": perimeter,
        "P0_A0_ratio": perimeter / (area + 1e-4),
        "fuel_continuity": fuel_continuity,
        "peatland_overlap_ratio": peat_overlap,
        "peat_depth_mean_cm": peat_depth_mean,
        "peat_depth_max_cm": peat_depth_max,
        "dist_to_true_firebreak_km": distance_to_firebreak,
        "dist_to_firebreak_km": distance_to_firebreak,
        "land_ratio": land_ratio,
        "valid_obs_ratio": valid_ratio,
        "seg_active_fire_ratio": float(base_seg[:, 0].mean()),
        "seg_burned_init_ratio": float(base_seg[:, 1].mean()),
        "seg_peat_forest_ratio": float(base_seg[:, 2].mean()),
        "seg_shrub_ratio": float(base_seg[:, 3].mean()),
        "seg_firebreak_ratio": float(base_seg[:, 4].mean()),
        "seg_cloud_sea_ratio": float(base_seg[:, 5].mean()),
        "cum_burned_final_ratio": float(seg_time[:, 1, -1].mean()),
        "cum_burned_growth": float(
            seg_time[:, 1, -1].mean() - seg_time[:, 1, 0].mean()
        ),
        "cum_burned_growth_since_initial": float(
            seg_time[:, 1, -1].mean() - base_seg[:, 1].mean()
        ),
        **summary,
    }
    return geometry_features, st_tensor


def _predict_st_features(
    st_tensor: np.ndarray, models: dict[str, Any]
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    torch = models["torch"]
    normalized = np.clip(
        (st_tensor - models["mean"]) / np.maximum(models["std"], 1e-6),
        -10.0,
        10.0,
    )
    values = torch.tensor(normalized[:, :, :-1], dtype=torch.float32).unsqueeze(0)
    transformer = models["transformer"]
    transformer.eval()
    with torch.no_grad():
        burned, latent, attention = transformer(values)
        cell_importance = (
            attention[0]
            .mean(dim=0)
            .mean(dim=0)
            .cpu()
            .numpy()
            .reshape(GRID_SIDE, GRID_SIDE)
        )
        burned_map = burned[0].cpu().numpy().reshape(GRID_SIDE, GRID_SIDE)
    features = {
        "st_pred_burned_mean": float(burned.mean().item()),
        "st_pred_burned_max": float(burned.max().item()),
        "st_attn_peak": float(cell_importance.max()),
        "st_attn_std": float(cell_importance.std()),
    }
    features.update(
        {
            f"st_lat_{index}": float(value)
            for index, value in enumerate(latent[0].cpu().numpy())
        }
    )
    diagnostics = {
        "attention_map": cell_importance.astype(np.float32),
        "pred_burned_map": burned_map.astype(np.float32),
    }
    return features, diagnostics


def _append_event_metadata(artifacts_dir: Path, row: dict[str, Any]) -> None:
    candidates = [
        artifacts_dir / "events_metadata.parquet",
        artifacts_dir / "events_metadata.csv",
        artifacts_dir / "events_metadata" / "events_metadata.parquet",
        artifacts_dir / "events_metadata" / "events_metadata.csv",
    ]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        path = artifacts_dir / "events_metadata" / "events_metadata.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = pd.DataFrame()
    elif path.suffix.lower() == ".parquet":
        existing = pd.read_parquet(path)
    else:
        existing = pd.read_csv(path)
    new_record = dict(row)
    if "alarm_date" in new_record and pd.notna(new_record["alarm_date"]):
        new_record["alarm_date"] = pd.Timestamp(new_record["alarm_date"]).isoformat()
    if "is_peatland" in new_record:
        new_record["is_peatland"] = bool(new_record["is_peatland"])
    new_row = pd.DataFrame([new_record])
    combined = pd.concat([existing, new_row], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(subset=["event_id"], keep="last")
    if "peat_depth_class" in combined.columns:
        combined["peat_depth_class"] = combined["peat_depth_class"].map(
            peat_depth_to_numeric
        )
    if path.suffix.lower() == ".csv":
        temp_path = path.with_suffix(".csv.tmp")
        combined.to_csv(temp_path, index=False)
    else:
        temp_path = path.with_suffix(".parquet.tmp")
        combined.to_parquet(temp_path, index=False)
    os.replace(temp_path, path)


def _append_feature_table(path: Path, record: dict[str, Any]) -> None:
    existing = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
    combined = pd.concat(
        [existing, pd.DataFrame([record])],
        ignore_index=True,
        sort=False,
    )
    combined = combined.drop_duplicates(subset=["event_id"], keep="last")
    temp_path = path.with_suffix(path.suffix + ".tmp")
    combined.to_parquet(temp_path, index=False)
    os.replace(temp_path, path)


def infer_event(
    event_row: pd.Series | dict[str, Any],
    all_points: pd.DataFrame,
    project_root: str | Path,
    artifacts_dir: str | Path,
    ee,
    models: dict[str, Any],
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run all model stages for one selected event and persist Tab 1 artifacts."""
    event = pd.Series(event_row).copy()
    event_id = str(event["event_id"])
    event_points = all_points[
        all_points["_cluster_id"] == int(event["_cluster_id"])
    ].copy()
    project_root = Path(project_root)
    artifacts_dir = Path(artifacts_dir)
    from ee.ee_exception import EEException
    from xgboost.core import XGBoostError

    if progress_callback:
        progress_callback(PROGRESS_STAGES[0])
    try:
        grid_tensor = _persist_spatial_inputs(
            event, event_points, project_root, artifacts_dir, ee
        )
    except (
        EEException,
        FirmsInputError,
        InferenceArtifactError,
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise RuntimeError(f"{PROGRESS_STAGES[0]} gagal: {exc}") from exc
    if progress_callback:
        progress_callback(PROGRESS_STAGES[1])
    try:
        geometry_features, st_tensor = _extract_geom_and_grid(
            event, grid_tensor, artifacts_dir
        )
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"{PROGRESS_STAGES[1]} gagal: {exc}") from exc
    if progress_callback:
        progress_callback(PROGRESS_STAGES[2])
    try:
        st_features, st_diagnostics = _predict_st_features(st_tensor, models)
    except (ImportError, KeyError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"{PROGRESS_STAGES[2]} gagal: {exc}") from exc
    diagnostics_dir = artifacts_dir / "st_diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        diagnostics_dir / f"{event_id}.npz",
        attention_map=st_diagnostics["attention_map"],
        pred_burned_map=st_diagnostics["pred_burned_map"],
    )
    feature_row = event.to_dict()
    feature_row.update(geometry_features)
    feature_row.update(st_features)
    if progress_callback:
        progress_callback(PROGRESS_STAGES[3])
    feature_names = models["selected_features"]
    feature_values = []
    for feature_name in feature_names:
        value = feature_row.get(feature_name, 0.0)
        if feature_name == "peat_depth_class":
            value = peat_depth_to_numeric(value)
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = 0.0
        feature_values.append(numeric if np.isfinite(numeric) else 0.0)
    vector = np.asarray([feature_values], dtype=np.float32)
    try:
        prediction_log = float(models["xgb"].predict(vector)[0])
    except (RuntimeError, ValueError, XGBoostError) as exc:
        raise RuntimeError(f"{PROGRESS_STAGES[3]} gagal: {exc}") from exc
    prediction_days = float(max(0.0, np.expm1(prediction_log)))
    feature_row["pred_y_log"] = prediction_log
    feature_row["pred_duration_days"] = prediction_days
    feature_row["event_id"] = event_id
    feature_row.pop("_cluster_id", None)
    try:
        _append_feature_table(
            artifacts_dir / "segearth_geom_features.parquet",
            {"event_id": event_id, **geometry_features},
        )
        _append_feature_table(
            artifacts_dir / "st_latent_features.parquet",
            {"event_id": event_id, **st_features},
        )
        _append_event_metadata(artifacts_dir, feature_row)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"Gagal menyimpan artefak event {event_id}: {exc}") from exc
    return feature_row
