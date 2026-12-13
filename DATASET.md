# Dokumentasi Dataset

Dokumen ini menjelaskan sumber, cakupan, struktur, distribusi, dan anotasi dataset proyek prediksi durasi kebakaran di Kalimantan Tengah. Dokumen membedakan katalog sumber penuh dari kohort yang benar-benar dipakai pada alur model. Angka dihitung dari artefak pada snapshot repositori ini; hitung ulang setelah pipeline dijalankan ulang.

## Ringkasan

- **Wilayah:** Provinsi Kalimantan Tengah, Indonesia.
- **Katalog sumber:** 3.114 baris pada `artifacts/events_metadata/events_metadata.csv` (2018–2024; padanan Parquet tersedia). Katalog ini bukan keseluruhan data yang masuk ke model.
- **Kohort end-to-end yang dipakai model:** **646 kejadian dari 2018–2019 saja**: 485 dari 2018 dan 161 dari 2019. Kohort dipilih dari irisan ID komposit SWIR dan fitur lingkungan.
- **Target model:** `duration_days`, variabel kontinu dalam hari, bukan kelas klasifikasi.
- **XGBoost:** 646 kejadian keseluruhan, dibagi kronologis menjadi 516 latih dan 130 uji.
- **Segmentasi dan ST:** 646 ID yang sama dipakai untuk analisis; folder masing-masing menyimpan 659 berkas, 13 ID di antaranya tidak masuk kohort terjajar yang dipakai model.
- **Data sumber asli tidak perlu diunggah ulang.** Jika tidak tersedia, ambil dari penyedia sumber dan simpan di lokasi yang sesuai dengan struktur di bawah. Periksa syarat penggunaan masing-masing penyedia.

## Sumber Data

| Sumber | Penggunaan | Berkas/lokasi dan rujukan |
|---|---|---|
| NASA FIRMS — MODIS, VIIRS Suomi-NPP, dan VIIRS NOAA-20/JPSS-1 | Deteksi titik panas aktif untuk penyaringan, pengelompokan kejadian, dan fitur FRP/waktu/lokasi. Pipeline mempertahankan deteksi dengan confidence tinggi (confidence numerik ≥ 90 atau kategori `H`). | Berkas CSV per sensor dan tahun di `raw_sources/firms/`. [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/country/) |
| SIPONGI KLHK | Data dan konteks kebakaran/hotspot Indonesia untuk persiapan dan pemeriksaan data. | Spreadsheet yang tersedia berada di `raw_sources/sipongi/`. [SIPONGI](https://sipongi.gakkum.kehutanan.go.id/) |
| Peta gambut/KHG | Menentukan tumpang tindih kejadian dengan lahan gambut dan kelas kedalaman. | Shapefile di `raw_sources/khg/`; metadata sumber layer mencantumkan layanan [Peta Lahan Gambut BIG](https://kspservices.big.go.id/satupeta/rest/services/PUBLIK/SUMBER_DAYA_ALAM_DAN_LINGKUNGAN/MapServer/6). README proyek juga merujuk data KLHK/BBSDLP. |
| Citra dan data lingkungan penginderaan jauh | Fitur spektral, termal, cuaca, kelembapan, SAR, dan topografi untuk pemodelan. | Diekstrak/diproses melalui [Google Earth Engine](https://developers.google.com/earth-engine/datasets/); antara lain Sentinel-2/Landsat, ERA5-Land, SMAP, Sentinel-1, Sentinel-5P, dan ALOS World 3D. Hasil turunan disimpan di `artifacts/`. |

Rentang 2018–2024 pada sumber mentah/katalog tidak berarti seluruh tahun tersebut masuk ke eksperimen model yang didokumentasikan di sini. Kohort fitur lengkap saat ini hanya mencakup 2018–2019.  

## Jumlah Data dan Pembagian

### Katalog sumber (sebelum pemilihan kohort model)

| Cakupan katalog | Periode berdasarkan tahun kejadian | Jumlah |
|---|---:|---:|
| Seluruh kejadian yang tercatat | 2018–2024 | 3.114 |

Metadata mencakup 25.508 deteksi hotspot yang telah diseragamkan pada `artifacts/hotspots.csv`. Jumlah deteksi bukan jumlah kejadian: beberapa deteksi digabung menjadi satu kejadian melalui klasterisasi spatio-temporal.

Kolom `split` pada katalog sumber menunjukkan 2.006 kejadian `train` (2018–2022) dan 1.108 `test` (2023–2024). **Pembagian tersebut bukan pembagian yang dipakai XGBoost dalam eksperimen 646 kejadian ini.** Setelah pemilihan kohort, notebook membentuk ulang split kronologis karena kohort tidak memiliki sampel 2023–2024.

### Kohort yang dipakai dari kejadian hingga XGBoost

| Tahap | Jumlah yang dipakai | Periode/catatan |
|---|---:|---|
| Kejadian dengan irisan komposit SWIR dan fitur lingkungan | **646** | 2018: 485; 2019: 161 |
| Segmentasi (`seg_masks`) yang cocok dengan kohort | **646** | 659 berkas tersedia; 13 ID tambahan tidak masuk kohort model |
| Masukan spatio-temporal (`st_input_tensor`) yang cocok dengan kohort | **646** | 659 berkas tersedia; 13 ID tambahan tidak masuk kohort model |
| Data XGBoost | **646** | 516 latih + 130 uji |

Split XGBoost adalah **80:20 secara kronologis** setelah kejadian diurutkan menurut waktu. Kedua bagian berasal dari kohort 2018–2019; 130 sampel uji bukan hold-out tahun 2023–2024. Metrik pada `evaluation_metrics.json` dihitung dari 130 sampel uji tersebut.

## Distribusi Target Durasi

Distribusi berikut dihitung pada **kohort model 646 kejadian (2018–2019)**. `duration_bin` adalah interval ringkasan untuk audit/stratifikasi; model memprediksi `duration_days` sebagai nilai kontinu.

Jumlah kejadian dipecah menurut kolom `is_peatland`: `True` dihitung sebagai lahan gambut dan `False` sebagai tanah mineral. Persentase pada setiap kolom dihitung dari total 646 kejadian, bukan dari subtotal baris. Kolom ini dipakai untuk pembagian ekosistem di tabel; bukan `peat_depth_class`.

| Interval durasi | Lahan gambut (n, %) | Tanah mineral (n, %) | Total kejadian (n, %) |
|---|---:|---:|---:|
| 0,5–3 hari | 144 (22,29%) | 451 (69,81%) | 595 (92,11%) |
| >3–14 hari | 30 (4,64%) | 18 (2,79%) | 48 (7,43%) |
| >14–30 hari | 2 (0,31%) | 0 (0,00%) | 2 (0,31%) |
| >30 hari | 0 (0,00%) | 1 (0,15%) | 1 (0,15%) |
| **Total** | **176 (27,24%)** | **470 (72,76%)** | **646 (100,00%)** |

Distribusi sangat tidak seimbang: kejadian berdurasi lebih dari 14 hari hanya 3 dari 646 kejadian.

## Anotasi dan Label

Anotasi kejadian dibentuk secara programatis dari deteksi dan data geospasial; katalog ini **bukan** himpunan label durasi yang seluruhnya ditinjau atau dianotasi manual.

### Durasi dan identitas kejadian

- `event_id`: ID kejadian, misalnya `KTG_2018_00001`.
- `alarm_date`: waktu deteksi pertama dalam klaster; `cont_date`: waktu deteksi terakhir. Timestamp disimpan dalam UTC.
- `duration_days`: dihitung sebagai selisih waktu deteksi terakhir dan pertama, ditambah 0,5 hari, dengan batas minimum 0,5 hari. Tambahan tersebut mengakomodasi resolusi lintasan satelit; karena itu label adalah **estimasi/proksi durasi kejadian dari pengamatan satelit**, bukan catatan resmi waktu pemadaman.
- `y_log`: transformasi target `ln(1 + duration_days)` yang digunakan pipeline pemodelan.
- `duration_bin`: interval turunan untuk ringkasan, bukan label kelas utama.

Klaster kejadian menggunakan DBSCAN spatio-temporal dengan radius spasial Haversine 5 km, jendela referensi 7 hari, serta toleransi jeda 3 hari untuk menangani jeda deteksi/asap bara gambut.

### Ekosistem dan kedalaman gambut

| Anotasi | Nilai | Jumlah | Proporsi |
|---|---|---:|---:|
| `is_peatland` | `False` | 470 | 72,76% |
| `is_peatland` | `True` | 176 | 27,24% |

Distribusi `peat_depth_class` pada seluruh katalog:

| Kelas | Jumlah | Proporsi |
|---|---:|---:|
| Mineral | 480 | 74,30% |
| Dangkal (<50 cm) | 4 | 0,62% |
| Sedang (50–100 cm) | 33 | 5,11% |
| Dalam (100–200 cm) | 58 | 8,98% |
| Sangat dalam (>200 cm) | 71 | 10,99% |

**Catatan kualitas:** terdapat 10 baris dalam kohort 646 dengan `is_peatland=True` tetapi `peat_depth_class=mineral`. Kedua kolom tidak sepenuhnya konsisten; jangan menganggap distribusi `peat_depth_class` identik dengan distribusi `is_peatland`.

Metadata lain mencakup centroid (`centroid_lat`, `centroid_lon`), proporsi gambut (`peatland_ratio`), jumlah hotspot, FRP maksimum/rata-rata, tahun, dan split.

### Skema `events_metadata`

| Kolom | Arti |
|---|---|
| `event_id` | Pengenal unik kejadian. |
| `alarm_date`, `cont_date` | Waktu deteksi pertama dan terakhir dalam UTC. |
| `duration_days`, `y_log` | Target durasi kontinu dan transformasi `ln(1 + duration_days)`. |
| `centroid_lat`, `centroid_lon` | Koordinat centroid kejadian dalam derajat lintang/bujur. |
| `is_peatland`, `peat_depth_class`, `peatland_ratio` | Penanda gambut, kelas kedalaman, dan proporsi area gambut. |
| `split`, `year` | Pembagian kronologis dan tahun kejadian. |
| `hotspot_count`, `max_frp`, `mean_frp` | Jumlah deteksi hotspot serta FRP maksimum dan rata-rata. |
| `duration_bin` | Interval durasi turunan untuk audit/stratifikasi. |

### Masker segmentasi

Masker di `artifacts/seg_masks/` merupakan keluaran segmentasi otomatis, bukan anotasi manual. Konfigurasi pipeline memakai enam kelas semantik: **Api Aktif, Burn Scar, Hutan, Semak, Kanal/Sungai,** dan **Awan/No-Data/Laut**. Perlakukan masker sebagai anotasi turunan model dan perhatikan potensi kesalahan segmentasi.

`artifacts/golden_sample_20/` berisi 20 contoh yang dipilih untuk audit/inspeksi lintas interval durasi dan ekosistem. Berkas ini bukan set uji independen dan tidak mengubah asal-usul programatis label.

## Struktur Folder

```text
raw_sources/
  firms/
    modis/             # CSV NASA FIRMS per tahun (2018–2024)
    viirs_snpp/        # CSV VIIRS Suomi-NPP per tahun
    viirs_jpss1/       # CSV VIIRS NOAA-20/JPSS-1 per tahun
  khg/                 # Shapefile peta gambut/KHG dan berkas pendamping
  sipongi/             # Spreadsheet sumber SIPONGI

artifacts/
  hotspots.csv                         # 25.508 deteksi FIRMS yang diseragamkan
  events_metadata/                     # Katalog sumber 3.114 baris; kohort model memilih 646 ID
  firms_kalteng_clean.parquet          # Titik panas bersih untuk wilayah kajian
  golden_sample_20/                    # Sampel audit 20 kejadian
  swir_nir_red_composites/             # Komposit spektral per kejadian
  base_grid_env/                       # Fitur lingkungan berbasis grid
  seg_masks/                           # 659 berkas tersedia; 646 ID kohort dipakai
  st_input_tensor/                     # 659 berkas tersedia; 646 ID kohort dipakai
  segearth_geom_features.parquet       # Fitur geometri segmentasi
  st_latent_features.parquet           # Fitur laten transformer
  models/                              # Model dan metadata seleksi fitur
  evaluation_report/                   # Tabel dan log evaluasi
  images/                              # Visualisasi dan dashboard evaluasi
  final_test_predictions.parquet       # Prediksi subset uji yang dievaluasi
```

Jumlah berkas fitur turunan dapat berbeda antar-folder karena tahapan pemrosesan dan kelengkapan data tidak sama. Untuk mereproduksi hasil yang dijelaskan di sini, gunakan irisan **646 ID kejadian dari 2018–2019**; jangan memasukkan 13 berkas segmentasi/ST tambahan atau menganggap seluruh 3.114 baris katalog masuk ke XGBoost. Notebook utama untuk menelusuri prosesnya adalah `notebooks/data_prep.ipynb` dan `notebooks/pipeline.ipynb`.

## Penggunaan dan Batasan

1. Pastikan sumber data tersedia lokal dan ikuti ketentuan penyedia; jangan menganggap lisensi kode sebagai lisensi dataset.
2. Jalankan persiapan data untuk membangun ulang katalog dan fitur. Jumlah kejadian dengan fitur lengkap dapat berubah jika input atau ketersediaan citra berubah.
3. Split uji 130 sampel hanya menguji urutan waktu berikutnya dalam periode 2018–2019; ini bukan evaluasi generalisasi ke tahun 2023–2024.
4. Pertimbangkan ketimpangan durasi dan batas interpretasi label saat melatih atau mengevaluasi model. Deteksi satelit yang jarang, tertutup awan, atau terlewat dapat memengaruhi estimasi waktu mulai/akhir kejadian.
