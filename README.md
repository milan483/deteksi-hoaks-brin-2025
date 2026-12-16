# Deteksi Hoaks Berita Politik Indonesia

Proyek akhir mata kuliah **Text Mining dan Natural Language Processing**. Proyek ini membandingkan Multinomial Naive Bayes dan LinearSVC untuk klasifikasi biner teks berita politik berbahasa Indonesia menggunakan preprocessing Sastrawi dan fitur TF-IDF. Eksperimen lanjutan melatih sebagian parameter IndoBERT dan membandingkannya pada data uji yang sama. Eksperimen cue-ablation tambahan mengukur sensitivitas model terhadap kelompok petunjuk leksikal.

> **Batas penggunaan:** model memperkirakan label yang terdapat pada dataset. Model ini bukan alat verifikasi fakta dan tidak boleh menjadi dasar tunggal untuk menyatakan suatu berita benar atau hoaks.

## Dataset

Dataset yang digunakan adalah [Indonesia Political Hoax Dataset, Mendeley Data Version 1](https://data.mendeley.com/datasets/mzx5rd397v/1), DOI [10.17632/mzx5rd397v.1](https://doi.org/10.17632/mzx5rd397v.1), dengan lisensi **CC BY 4.0** sebagaimana dicantumkan penerbit. Dataset berisi teks berita politik dan label hoaks/non-hoaks. CSV mentah tidak disertakan di repository; lihat [`data/raw/README.md`](data/raw/README.md) untuk tautan, atribusi, dan tata letak berkas.

Project Idea Canvas awal merencanakan klasifikasi judul berita dari beberapa portal, sedangkan implementasi yang terdokumentasi di repository ini menggunakan teks artikel dari dataset Mendeley. Perubahan ruang lingkup tersebut dicatat agar metodologi dan hasil tidak disalahartikan sebagai eksperimen atas dataset judul berita awal.

Pemetaan label yang digunakan proyek adalah `0 = fakta/non-hoaks` dan `1 = hoaks`. Pemetaan ini mengikuti keterangan pada studi Fathin et al. (2024) untuk dataset Kaggle terkait yang ditautkan oleh Mendeley. Karena dataset Mendeley juga memuat data tambahan, pemetaan label pada seluruh komponen data belum diverifikasi secara independen; lihat [catatan dataset](docs/DATASET.md).

## Hasil baseline

| Model | CV macro-F1 (mean ± SD) | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.9289 ± 0.0040 | 0.8838 | 0.8582 | 0.8556 |
| LinearSVC | **0.9747 ± 0.0030** | **0.9663** | **0.9783** | **0.9781** |

LinearSVC dipilih berdasarkan macro-F1 cross-validation pada training split. Pada test set, confusion matrix dengan urutan label `[fakta, hoaks]` adalah `[[657, 29], [3, 785]]`. Rincian metodologi, cue-ablation, dan batas interpretasi ada di [`docs/RESULTS.md`](docs/RESULTS.md).

## Pipeline

1. Audit skema, missing values, label, dan duplikasi persis.
2. Deteksi kandidat near-duplicate menggunakan TF-IDF character n-gram dan cosine similarity. Hasilnya disimpan sebagai CSV beserta manifest yang mengikat laporan ke isi, urutan, label, dan split dataset yang dinormalisasi.
3. Pengelompokan kandidat dan pembagian data. Persiapan data menolak laporan atau manifest yang hilang, kedaluwarsa, berubah, atau tidak sesuai skema; laporan tanpa kandidat tetap valid jika memiliki header dan manifest yang cocok.
4. Preprocessing: Unicode NFKC, case-folding, penghapusan URL/email/HTML, tokenisasi, normalisasi singkatan, stopword removal dengan perlindungan negasi, stemming Sastrawi, dan pelestarian angka.
5. TF-IDF unigram/bigram.
6. Perbandingan Multinomial Naive Bayes dan LinearSVC.
7. Evaluasi 5-fold StratifiedGroupKFold, validation sekunder, dan test final.
8. Uji sensitivitas cue-ablation sebagai analisis tambahan.

Rincian tersedia di [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Menjalankan proyek

Gunakan Python 3.12. Buat environment dan pasang dependensi:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Unduh dataset sesuai [`data/raw/README.md`](data/raw/README.md), lalu jalankan seluruh pipeline dari root repository:

```bash
python scripts/audit_dataset.py
python scripts/detect_near_duplicates.py
python scripts/prepare_data.py
python -u scripts/run_experiment.py

for variant in baseline drop_domains drop_publishers drop_fact_check_phrases \
               drop_hoax_terms drop_editorial_metadata drop_all_cues; do
  python scripts/run_cue_ablation.py --variant "$variant"
done

python -m unittest discover -s tests -v
```

Notebook utama tersedia di [`notebooks/Project_Akhir_Deteksi_Hoaks_BRIN.ipynb`](notebooks/Project_Akhir_Deteksi_Hoaks_BRIN.ipynb). Buka notebook setelah dataset diunduh dan dependensi dipasang; notebook menggunakan interpreter kernel aktif dan tidak memasang paket secara otomatis.

### Eksperimen IndoBERT

Setelah eksperimen klasik menghasilkan `data/processed/dataset_preprocessed_sastrawi.csv` dan `reports/test_metrics.csv`, pasang [dependensi IndoBERT](requirements-indobert.txt) dalam lingkungan Python 3.12 terpisah yang juga memiliki dependensi utama. Pelatihan diuji pada CPU dengan PyTorch 2.15.0+cpu dari indeks resmi PyTorch. Jalankan [notebook IndoBERT](notebooks/IndoBERT.ipynb) dari kernel baru. Pemuatan awal mengunduh sekitar 498 MB bobot pralatih dari Hugging Face. Eksperimen CPU memerlukan sekitar 30 menit pada Ryzen 5 5600. Jika memakai nbconvert, beri waktu minimal satu jam per sel.

Notebook memeriksa checksum data dan menyimpan metrik serta parameter yang dilatih di `reports/indobert/`. Reproduksi dimulai dari bobot pralatih dan mempertahankan pembagian data eksperimen klasik. Lihat [metode dan hasil](docs/INDOBERT.md).

Demo lokal dapat dijalankan tanpa dataset mentah menggunakan model LinearSVC yang disertakan:

```bash
python demo/hoax_demo.py --text "Teks berita yang ingin diuji"
```

## Struktur repository

- `src/`: preprocessing, transformasi cue-ablation, serta validasi fingerprint dan laporan near-duplicate.
- `scripts/`: audit dataset, near-duplicate detection, persiapan data, training/evaluasi, dan cue-ablation.
- `tests/`: unit dan integration tests.
- `notebooks/`: notebook eksperimen klasik dan IndoBERT.
- `models/`: model LinearSVC dan metadata eksperimen klasik.
- `demo/`: demo CLI lokal.
- `docs/`: metodologi, dataset, hasil, keterbatasan, referensi, dan informasi lisensi.
- `figures/`: visualisasi agregat hasil eksperimen.

## Batasan utama

- Dataset hanya mencakup berita politik Indonesia; hasil tidak membuktikan generalisasi ke semua berita atau topik.
- Dataset tidak menyediakan metadata sumber/penerbit per artikel, sehingga source-held-out evaluation tidak dapat dilakukan.
- Panjang teks berbeda antar-label dan dapat menjadi petunjuk yang dipelajari model.
- Kandidat near-duplicate diperoleh secara heuristik; hasilnya bukan jaminan tidak ada kemiripan tersisa.
- Daftar kandidat alias publisher disusun dari training split penuh sebelum cross-validation. Aktivasi alias dilakukan per fold, tetapi CV untuk varian publisher dan seluruh cue bersifat eksploratif, bukan estimasi nested yang sepenuhnya fold-independent.
- Lihat [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) sebelum menafsirkan metrik.

## Referensi dan lisensi

Daftar referensi ada di [`docs/REFERENCES.md`](docs/REFERENCES.md). Lisensi dataset dan status lisensi kode proyek dibedakan di [`docs/LICENSING.md`](docs/LICENSING.md). Repository ini belum menetapkan lisensi terpisah untuk kode proyek.
