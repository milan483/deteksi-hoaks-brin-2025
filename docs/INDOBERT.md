# Perbandingan dengan IndoBERT

IndoBERT Base P1 menggunakan teks artikel sebelum stemming. Naive Bayes dan LinearSVC menggunakan TF-IDF dengan preprocessing Sastrawi. Ketiganya dievaluasi pada 1.474 artikel uji yang sama.

| Model | Akurasi | Precision macro | Recall macro | Macro-F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.8582 | 0.8657 | 0.8530 | 0.8556 |
| LinearSVC | 0.9783 | 0.9799 | 0.9770 | 0.9781 |
| IndoBERT | 0.9830 | 0.9826 | 0.9834 | 0.9830 |

| Model | Artikel fakta yang ditandai hoaks | Hoaks yang terlewat |
|---|---:|---:|
| LinearSVC | 29 | 3 |
| IndoBERT | 8 | 17 |

IndoBERT memperoleh macro-F1 tertinggi. LinearSVC lebih jarang melewatkan artikel berlabel hoaks pada pengujian ini. Demo CLI tetap menggunakan LinearSVC.

## Pelatihan dan pemilihan model

- Data hasil persiapan berisi 14.390 artikel latih, 1.459 artikel validasi, dan 1.474 artikel uji. Notebook memeriksa fingerprint, distribusi label, dan pemisahan grup.
- IndoBERT membaca maksimal 96 token per artikel. Kami melatih blok encoder terakhir dan lapisan klasifikasi selama dua epoch dengan ukuran batch 16 dan seed 42. Sebanyak 7.089.410 parameter diperbarui.
- AdamW memakai laju pembelajaran 0.00003 untuk blok encoder dan 0.0003 untuk lapisan klasifikasi. Macro-F1 validasi naik dari 0.9924 pada epoch pertama menjadi 0.9931 pada epoch kedua. Epoch kedua dipilih sebelum pengujian.
- Model klasik dilatih ulang dengan gabungan data latih dan validasi. IndoBERT menggunakan data validasi untuk memilih epoch. Hasil membandingkan tiga sistem dengan prosedur pelatihan dan representasi teks yang berbeda.
- Hilangnya konteks setelah 96 token belum diukur secara terpisah. Skor juga belum mengukur generalisasi ke sumber atau periode berbeda.

## Reproduksi

Jalankan [notebook IndoBERT](../notebooks/IndoBERT.ipynb) setelah menyelesaikan [eksperimen klasik](../README.md#menjalankan-proyek). Notebook mengunci revisi konfigurasi, tokenizer, bobot dasar, dan fingerprint data. Berkas `best.safetensors` yang dihasilkan berisi parameter yang diperbarui. Untuk mengevaluasi ulang, muat parameter itu di atas revisi bobot dasar yang sama.

Berkas [metrik agregat](indobert-metrics.json) mencatat revisi model, versi dependensi utama, skor validasi, dan matriks kesalahan. Dalam urutan label `[fakta, hoaks]`, matriks uji IndoBERT adalah `[[678, 8], [17, 771]]`. Pemuatan ulang parameter terlatih menghasilkan matriks yang identik pada verifikasi lokal. Pengujian CI menjalankan rangkaian uji proyek dan pelatihan IndoBERT diverifikasi secara lokal.
