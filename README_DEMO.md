# Prototipe Aplikasi Demo Lokal — Prediksi Durasi Karhutla Gambut Indonesia

Paket ini berisi file aplikasi interaktif dan notebook uji coba model untuk memenuhi komponen:
> **Prototype atau Aplikasi Demo** – file aplikasi, notebook, atau tautan sistem yang dapat digunakan untuk mencoba model.

## Isi Paket
1. `app.py` — Aplikasi web interaktif berbasis **Streamlit** yang dapat dijalankan secara lokal.
2. `demo_prototype.ipynb` — **Jupyter Notebook** interaktif untuk menguji inferensi model secara bertahap.
3. `requirements_demo.txt` — Daftar pustaka Python untuk menjalankan aplikasi demo.

## Cara Menjalankan di Lokal

### 1. Penempatan Berkas (Disarankan)
Salin berkas `app.py` dan `demo_prototype.ipynb` ke dalam folder utama proyek lokal Anda:
`c:\Users\ASUS\Ilmu\Pembelajaran\Proyek\wildfire_peat_duration\`

Aplikasi akan **secara otomatis mendeteksi** folder `artifacts/` (`models/`, `events_metadata`, `segearth_geom_features.parquet`, `st_latent_features.parquet`, `seg_masks/`, dan `swir_nir_red_composites/`). Jika dijalankan di komputer terpisah tanpa folder `artifacts/`, aplikasi otomatis beralih ke **Mode Standalone Demo** dengan dataset sampel 4 kuadran terkalibrasi sehingga tetap dapat diuji sepenuhnya tanpa error.

Tab 3 menyediakan dua mode:
- **Mode A — NASA FIRMS E2E:** unggah satu atau beberapa berkas regional `7d` atau harian `.csv` / `.txt`, atur radius dan toleransi waktu klaster serta filter confidence per sensor, pratinjau event Kalimantan Tengah, pilih kejadian, lalu jalankan ekstraksi GEE dan model lokal. Nilai awal klaster adalah jarak haversine `5 km` dan selisih waktu `3 hari`; connected components membuat pengelompokan bersifat transitif. FRP bukan metrik pengelompokan, tetapi digunakan untuk membobot centroid. Grid, jendela ST 72 jam, checkpoint ST, dan bobot XGBoost tetap mengikuti konfigurasi model terlatih. Hasilnya menyertakan visual komposit satelit, segmentasi SegEarth-OV3, peta atensi dan prediksi terbakar ST-Transformer, fitur masukan XGBoost, serta metrik pertumbuhan terbakar sejak mask awal. Mode ini membutuhkan artefak model di `artifacts/models/`, shapefile `raw_sources/khg/khg_kalteng.shp`, dependensi lengkap dari `env/requirements.txt`, `GEE_PROJECT_ID` di `env/.env`, serta autentikasi Earth Engine lokal yang sudah aktif.
- **Mode B — Fitur Tabular:** unggah `.csv` atau `.parquet` seperti alur batch sebelumnya; mode ini tetap dapat dipakai untuk inferensi tabular.

### 2. Instalasi Dependensi
```bash
pip install -r requirements_demo.txt
```

### 3. Menjalankan Aplikasi Demo Web (Streamlit)
```bash
streamlit run app.py
```
Buka peramban (browser) di alamat lokal `http://localhost:8501`.

### 4. Menjalankan Notebook Uji Coba
```bash
jupyter notebook demo_prototype.ipynb
```
