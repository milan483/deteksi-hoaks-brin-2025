# Deteksi Hoaks Berita Politik Indonesia

Klasifikasi label artikel politik dengan TF-IDF, Naive Bayes, LinearSVC, dan IndoBERT.

## Siapkan dataset dan lingkungan

Unduh [Indonesia Political Hoax Dataset, versi 1](https://doi.org/10.17632/mzx5rd397v.1) oleh Hidayati, Santosa, dan Shaleha (2025), berlisensi CC BY 4.0. Buat direktori `data/raw/Indonesia Political Hoax Dataset/` dan salin tiga CSV asli ke dalamnya.

- `combined_train.csv`
- `combined_val.csv`
- `combined_test.csv`

Dari direktori utama repositori, buat lingkungan Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Jalankan eksperimen

1. Jalankan semua sel [notebook utama](notebooks/Project_Akhir_Deteksi_Hoaks_BRIN.ipynb) untuk audit, persiapan data, pelatihan model klasik, dan cue-ablation.
2. Untuk IndoBERT, pasang juga [dependensi tambahan](requirements-indobert.txt) dalam lingkungan yang menjalankan kernel notebook. Pada CPU, PyTorch dapat dipasang dari indeks resmi CPU sebelum memasang dependensi IndoBERT.
3. Buka kernel baru dan jalankan semua sel [notebook IndoBERT](notebooks/IndoBERT.ipynb). Notebook memakai CSV olahan dan metrik dari langkah 1. Pada pemuatan pertama, proses mengunduh sekitar 498 MB bobot pralatih. Jika memakai nbconvert di CPU, beri waktu minimal satu jam per sel.

Grafik, metadata, hasil eksperimen, dan model IndoBERT dihasilkan secara lokal. Skrip pipeline ada di `scripts/`.

## Jalankan demo dan tes

Demo LinearSVC memakai model yang tersedia di `models/` dan dapat dijalankan tanpa mengunduh CSV.

```bash
python demo/hoax_demo.py --text "Teks berita yang ingin diuji"
python -m unittest discover -s tests -v
```

Muat berkas joblib dari sumber tepercaya. Prediksi mengikuti label dataset. Untuk memeriksa kebenaran klaim, gunakan sumber dan bukti primer.
