# Demo CLI

Demo ini memuat `models/best_model_pipeline.joblib` dan memprediksi label dataset untuk satu teks berita politik berbahasa Indonesia.

Dari root repository, jalankan:

```bash
python demo/hoax_demo.py --text "Teks berita yang ingin diuji"
```

Tanpa `--text`, program meminta input secara interaktif. Demo tidak mengirim atau menyimpan input. LinearSVC tidak dikalibrasi sebagai model probabilistik; karena itu demo tidak menampilkan probabilitas. Hasilnya bukan verifikasi fakta dan tidak menggantikan pemeriksaan sumber, tanggal, konteks, serta bukti primer.
