# OryzaLab — Aplikasi Desktop Rust (Tauri v2) Klasifikasi Penyakit Daun Padi

Aplikasi desktop *native* berbasis **Rust (Tauri v2)** untuk proyek:
**Klasifikasi Penyakit Daun Padi Berbasis Citra Digital Menggunakan Ekstraksi Fitur MobileNetV2 dan Algoritma Naive Bayes**

Aplikasi ini berjalan **100% offline** di laptop lokal menggunakan artefak hasil pelatihan dari [repository notebook Google Colab](https://github.com/bintang-r/klasifikasi-daun-padi-notebook) tanpa perlu melatih ulang ataupun menjalankan Python.

## Fitur Utama
1. **Inspeksi Langsung (Foto, Video, & Kamera Real-Time):**
   - Unggah foto (JPG/PNG/WebP/BMP), putar video (MP4/WebM), atau aktifkan kamera *real-time*.
   - Menampilkan **persentase probabilitas seluruh 6 kelas** (`Bercak`, `Blas`, `Hawar Daun`, `Hawar Pelepah`, `Tungro`, `Sehat`, total 100%) dengan penyakit tertinggi sebagai prediksi utama.
   - **Filter Penolak Objek Bukan Daun Padi (OOD Gate):** menolak wajah, ruangan, meja, benda acak, dsb. secara otomatis menggunakan 3 sinyal (Cosine Similarity fitur MobileNetV2 1.280-dim, GaussianNB Log-Likelihood & RMS Mahalanobis, dan proporsi piksel daun HSV).
   - **Estimasi Tingkat Keparahan Daun (HSV Citra Digital):** menampilkan `%` luas area bercak/lesi, kategori (**Ringan / Sedang / Berat**), dan toggle **Overlay Masking Bercak Merah**.
   - **Perhitungan Step-by-Step Naive Bayes:** menampilkan tabel *Prior* $P(C_k)$, *Log-Prior*, *Log-Likelihood*, *Joint Log-Posterior*, dan *Probabilitas (%)* secara langsung.
   - **Grafik Analisis Langsung per Upload/Frame:** Grafik Probabilitas Naive Bayes (%), Log-Likelihood vs Joint Log-Posterior, Spektrum 1.280 Fitur MobileNetV2 (16 grup kanal + top 8 kanal), Komposisi Piksel Daun HSV, **Konteks Confusion Matrix** (menyorot kelas terprediksi), dan Timeline Probabilitas Live (Video/Kamera).
2. **Historis Analisis Persisten (Tersimpan Otomatis di Disk):**
   - Setiap foto yang diunggah otomatis tersimpan (beserta thumbnail, overlay HSV, hasil klasifikasi, dan grafik lengkapnya), serta tombol **Simpan Snapshot ke Historis** pada mode Video & Kamera.
   - Dilengkapi filter per kelas, grafik ringkasan historis, pratinjau penuh analisa sebelumnya, tombol **Buka di Inspeksi**, dan hapus item/semua historis.
3. **Dashboard Evaluasi & Grafik (dari `evaluation_report.json`):**
   - Ringkasan KPI 19.165 dataset, Akurasi Test, Macro F1, Macro ROC-AUC, 5-Fold CV, & tingkat penolakan OOD.
   - Grafik distribusi kelas, perbandingan 7 varian Naive Bayes, kurva tuning `var_smoothing`, Heatmap Confusion Matrix interaktif (% & jumlah sampel), Kurva ROC-AUC multi-kelas, dan scatter plot Proyeksi PCA 2D.
3. **Pembaruan Model 1-Klik (`rust_desktop_bundle.zip`):**
   - Sudah menyertakan artefak terlatih di `models/` (`mobilenetv2_features.onnx`, `naive_bayes_model.json`, `evaluation_report.json`), dan mendukung impor ulang `rust_desktop_bundle.zip` baru kapan saja langsung dari UI.

## Menjalankan di Lokal
```bash
pnpm install
pnpm tauri dev
```

## Build Installer / Executable Standalone
```bash
pnpm tauri build
```

## Pengujian Paritas Numerik (Rust vs Google Colab)
```bash
cd src-tauri
cargo test
```
Pengujian ini memverifikasi bahwa implementasi *native* Rust menghasilkan probabilitas, log-likelihood, cosine similarity, dan keputusan OOD yang identik (`selisih < 1e-6`) dengan output Google Colab (`verification_sample`), sekaligus menguji penolakan citra non-daun padi melalui MobileNetV2 ONNX (`tract-onnx`).
