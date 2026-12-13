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
