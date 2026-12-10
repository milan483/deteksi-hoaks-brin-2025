# Keterbatasan dan interpretasi

1. **Cakupan domain.** Dataset hanya berisi berita politik Indonesia. Metrik tidak membuktikan generalisasi ke topik, bahasa, atau periode lain.
2. **Provenance sumber.** CSV tidak menyediakan metadata sumber/penerbit per artikel. Source-held-out evaluation tidak dapat dilakukan dan pengaruh sumber tidak dapat dipisahkan secara langsung dari isi teks.
3. **Label mapping.** Mapping `0 = fakta/non-hoaks`, `1 = hoaks` mengikuti studi pada dataset Kaggle terkait. Versi Mendeley menambahkan data lain; konsistensi label pada seluruh baris tambahan belum diverifikasi secara independen.
4. **Panjang dan gaya teks.** Distribusi panjang teks berbeda antar-label. Model dapat memanfaatkan panjang, gaya, atau struktur editorial selain semantik isi.
5. **Near-duplicate detection.** Pencarian 10 tetangga terdekat pada character n-gram dan threshold 0,95 merupakan heuristik, bukan jaminan semua duplikasi atau kemiripan semantik terdeteksi.
6. **Publisher-ablation CV.** Daftar kandidat publisher disusun dari keseluruhan training split sebelum CV. Aktivasi alias dilakukan per fold, tetapi seleksi daftar kandidat tidak nested; skor CV untuk varian publisher dan seluruh cue harus diperlakukan eksploratif.
7. **Interpretasi dokumen.** Artikel faktual dapat mengutip atau membahas klaim hoaks. Label dokumen tidak selalu sama dengan status kebenaran setiap klaim di dalamnya.
8. **Bukan fact-checker.** Prediksi hanya memperkirakan label dataset. Hasil tidak menggantikan pemeriksaan sumber, tanggal, konteks, dan bukti primer.

Untuk alasan tersebut, angka accuracy/F1 harus ditafsirkan sebagai performa pada dataset dan pembagian data ini, bukan tingkat keberhasilan verifikasi kebenaran berita di dunia nyata.
