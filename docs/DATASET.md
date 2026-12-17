# Dataset dan provenance

## Sumber

Hidayati, N. N., Santosa, A., dan Shaleha, S. (2025), *Indonesia Political Hoax Dataset*, Version 1, Mendeley Data, DOI [10.17632/mzx5rd397v.1](https://doi.org/10.17632/mzx5rd397v.1). Halaman penerbit menjelaskan bahwa data mencakup artikel berita politik terpilih dari dataset Kaggle dan data tambahan dari platform berita daring; dataset dibagi menjadi kelompok hoaks dan non-hoaks. Halaman tersebut mencantumkan lisensi CC BY 4.0.

Dataset terkait yang ditautkan oleh Mendeley: [Indonesian Fact and Hoax Political News](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news). Data mentah tidak diunggah ke repository ini. Unduh versi yang sama dan ikuti petunjuk di [bagian Dataset di README](../README.md#dataset).

## Label

Mapping yang digunakan pipeline adalah `0 = fakta/non-hoaks` dan `1 = hoaks`. Fathin et al. (2024) menyebut `0 = FACT` dan `1 = HOAX` untuk dataset Kaggle terkait. Mendeley menyatakan bahwa versinya juga menggabungkan data tambahan; belum ada bukti yang memverifikasi mapping setiap baris tambahan secara terpisah. Karena itu, mapping di sini harus dipahami sebagai konvensi proyek yang diadopsi dari dataset terkait, bukan audit label independen atas seluruh data.

## Audit dan pembagian data

Hasil audit lokal pada tiga CSV sumber:

- Baris awal: 18.310.
- Teks unik setelah normalisasi: 17.326.
- Duplikasi persis yang dihapus: 984.
- Kandidat near-duplicate: 67 pasangan pada cosine similarity ≥ 0,95; 24 pasangan berasal dari split sumber yang berbeda.
- Tiga dokumen tidak memiliki token berguna setelah preprocessing dan dikeluarkan sebelum pemodelan.
- Dokumen yang digunakan untuk model: 17.323.

| Split | Fakta/non-hoaks | Hoaks | Total |
|---|---:|---:|---:|
| Train | 6.772 | 7.618 | 14.390 |
| Validation | 698 | 761 | 1.459 |
| Test | 686 | 788 | 1.474 |

Kandidat near-duplicate diperoleh dengan TF-IDF character n-gram (3–5), cosine similarity, dan pencarian 10 tetangga terdekat. Kandidat dengan label sama digabungkan ke grup; grup ditempatkan pada split paling awal. Ini pendekatan heuristik dan tidak menjamin semua duplikasi semantik terdeteksi.

## Atribusi

Saat menggunakan atau mengadaptasi dataset, kutip Hidayati et al. (2025), pertahankan atribusi, dan ikuti syarat CC BY 4.0. Repository ini hanya menyimpan tautan dataset, bukan salinan CSV mentah.
