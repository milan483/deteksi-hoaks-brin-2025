# Metodologi

## Formulasi masalah

Klasifikasi biner teks berita politik berbahasa Indonesia ke label fakta/non-hoaks atau hoaks sesuai label dataset. Unit analisis adalah teks artikel, bukan klaim individual yang mungkin dikutip atau dibahas oleh artikel.

## Audit dan persiapan data

1. Baca tiga CSV sumber dan periksa skema `cleaned`/`label`, missing values, tipe data, dan distribusi label.
2. Normalisasi teks menggunakan Unicode NFKC, case-folding, dan whitespace normalization.
3. Hapus duplikasi persis; jika teks identik memiliki label konflik, proses persiapan berhenti.
4. Cari kandidat near-duplicate menggunakan TF-IDF character n-gram 3–5, maksimum 150.000 fitur, cosine similarity ≥ 0,95, dan 10 tetangga terdekat. Detector menyimpan CSV dengan skema tetap dan manifest berisi fingerprint dataset serta hash laporan.
5. Sebelum pengelompokan, persiapan data memverifikasi keberadaan, versi skema/algoritma, fingerprint dataset, hash laporan, indeks dokumen, label, split sumber, dan cuplikan teks. Laporan atau manifest yang hilang, kedaluwarsa, atau tidak valid menyebabkan proses berhenti. CSV header-only dengan nol kandidat merupakan hasil valid.
6. Gabungkan kandidat berlabel sama ke grup dan tempatkan grup pada split sumber paling awal (train, lalu validation, lalu test).
7. Simpan data hasil persiapan ke `data/processed/`; data hasil generasi tidak disimpan di Git.

## Preprocessing

Pipeline Sastrawi melakukan normalisasi Unicode NFKC dan case-folding; menghapus URL, email, dan HTML; tokenisasi berbasis pola; normalisasi singkatan; stopword removal dengan perlindungan kata negasi; stemming Sastrawi; dan mempertahankan token numerik. Implementasi stemmer menggunakan dictionary berbasis set dan cache untuk mengurangi biaya pencarian.

Tiga dokumen yang menjadi kosong setelah preprocessing dasar dikeluarkan dari training, validation, dan test. Jumlah tersebut dicatat dalam metadata eksperimen.

## Representasi fitur

TF-IDF unigram dan bigram dengan `min_df=2`, `max_features=120000`, `sublinear_tf=True`, `strip_accents="unicode"`, dan tipe data `float32`.

## Model dan evaluasi

Model yang dibandingkan:

- Multinomial Naive Bayes (`alpha=0.5`).
- LinearSVC (`C=1.0`, random state 42).

Evaluasi training menggunakan 5-fold StratifiedGroupKFold (shuffle, random state 42) dengan `group_id` agar grup near-duplicate yang terdeteksi tidak terpisah antar-fold. Pemilihan model berdasarkan mean CV macro-F1. Validation digunakan sebagai pelaporan sekunder. Pipeline akhir dilatih ulang pada train + validation, kemudian dievaluasi pada test set.

## Cue-ablation

Eksperimen tambahan menguji tujuh varian: baseline; penghapusan domain; publisher; frasa fact-check; istilah hoaks; metadata editorial; dan seluruh cue. Varian menggunakan classifier, TF-IDF, split, serta indeks fold yang sama.

Daftar kandidat alias publisher adalah daftar tetap yang disusun setelah memeriksa training split penuh. Aktivasi alias pada setiap estimator dilakukan hanya dari data fit fold, tetapi pemilihan daftar kandidat itu sendiri tidak nested di dalam cross-validation. Oleh sebab itu, skor CV untuk `drop_publishers` dan `drop_all_cues` bersifat eksploratif. Test set tidak digunakan untuk menyusun daftar alias atau tuning. Penghapusan publisher juga dapat menghilangkan entitas yang bermakna.

Cue-ablation mengukur sensitivitas performa terhadap kelompok token yang dihapus; hasilnya bukan estimasi kausal dan tidak membuktikan bahwa model hanya mempelajari shortcut.
