# Hasil eksperimen

## Baseline

| Model | CV macro-F1 (mean ± SD) | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.9289 ± 0.0040 | 0.8838 | 0.8582 | 0.8556 |
| LinearSVC | **0.9747 ± 0.0030** | **0.9663** | **0.9783** | **0.9781** |

LinearSVC dipilih berdasarkan mean macro-F1 cross-validation pada training split. Validation digunakan sebagai pelaporan sekunder. Pipeline akhir dilatih ulang pada train + validation dan dievaluasi pada test set.

Confusion matrix LinearSVC pada test set, dengan urutan label `[fakta, hoaks]`:

| Aktual \ Prediksi | Fakta | Hoaks |
|---|---:|---:|
| Fakta | 657 | 29 |
| Hoaks | 3 | 785 |

![Confusion matrix LinearSVC](../figures/confusion_matrix_linearsvc.png)

## Cue-ablation

Semua varian menggunakan 5-fold StratifiedGroupKFold, split, indeks fold, TF-IDF, dan LinearSVC yang sama. Angka berikut dibulatkan empat desimal.

| Varian | Cue dihapus | CV macro-F1 | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---:|---:|---:|---:|
| Baseline | — | 0.9747 ± 0.0030 | 0.9663 | 0.9781 | 0.9783 |
| Drop domains | Domain/URL | 0.9734 ± 0.0020 | 0.9635 | 0.9774 | 0.9776 |
| Drop publishers | Nama publisher/platform | 0.9740 ± 0.0024 | 0.9670 | 0.9788 | 0.9790 |
| Drop fact-check phrases | Frasa fact-check | 0.9742 ± 0.0026 | 0.9677 | 0.9774 | 0.9776 |
| Drop hoax terms | Istilah hoaks | 0.9746 ± 0.0024 | 0.9670 | 0.9781 | 0.9783 |
| Drop editorial metadata | Metadata editorial di bagian akhir | 0.9691 ± 0.0039 | 0.9559 | 0.9637 | 0.9640 |
| Drop all cues | Semua kelompok di atas | 0.9656 ± 0.0022 | 0.9483 | 0.9568 | 0.9573 |

![Perbandingan cue-ablation](../figures/cue_ablation_test_f1.png)

Penghapusan metadata editorial menghasilkan penurunan test macro-F1 sebesar 0.0144 dibanding baseline; penghapusan seluruh cue menghasilkan penurunan 0.0213. Penghapusan domain dan frasa fact-check masing-masing mengubah test macro-F1 sekitar 0.0007. Hasil ini menunjukkan sensitivitas terhadap kelompok token yang diuji, bukan bukti kausal bahwa model hanya mempelajari shortcut.

Penghapusan metadata editorial memotong teks mulai marker `referensi`, `sumber`, `editor`, atau `penulis` yang muncul pada 40% bagian akhir dokumen. Pada training split, aturan ini memengaruhi 27.3% dokumen hoaks dan 0.6% dokumen fakta; pada test split, 11.7% dokumen hoaks dan 0.3% dokumen fakta.

**Batas evaluasi publisher:** daftar kandidat alias publisher bersifat tetap dan disusun dari training split penuh sebelum CV. Aktivasi alias dilakukan hanya dari training fold, tetapi pemilihan daftar kandidat tidak nested di dalam CV. Karena itu, skor CV untuk `drop_publishers` dan `drop_all_cues` bersifat eksploratif. Test set tidak digunakan untuk menyusun daftar alias atau tuning.

## Interpretasi

- LinearSVC memberi performa tertinggi di antara model baseline yang diuji pada dataset dan split ini.
- Metadata editorial merupakan kelompok cue yang paling berpengaruh pada eksperimen penghapusan ini.
- Tidak ada varian yang membuktikan hubungan kausal atau mengukur kemampuan verifikasi fakta.
- Seluruh angka harus dibaca bersama [keterbatasan studi](LIMITATIONS.md), terutama ketiadaan metadata sumber dan perbedaan panjang teks antar-label.

## IndoBERT

Perbandingan tiga model, matriks kesalahan, dan batas interpretasi tersedia di [hasil IndoBERT](INDOBERT.md).
