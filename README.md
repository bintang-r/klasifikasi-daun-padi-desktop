# OryzaLab — Aplikasi Desktop Rust (Tauri v2) Klasifikasi Penyakit Daun Padi

Aplikasi desktop *native* berbasis **Rust (Tauri v2)** + **TypeScript (Chart.js)** untuk proyek:
**Klasifikasi Penyakit Daun Padi Berbasis Citra Digital Menggunakan Ekstraksi Fitur MobileNetV2 dan Algoritma Naive Bayes**

Aplikasi ini berjalan **100% offline** di laptop lokal menggunakan artefak hasil pelatihan dari [`bintang-r/klasifikasi-daun-padi-notebook`](https://github.com/bintang-r/klasifikasi-daun-padi-notebook) tanpa perlu melatih ulang ataupun menjalankan Python.

> **Panduan Visual Fitur, Label Grafik, & Arti Angka (dengan Border Merah):** lihat **[`DEKSTOP-DOC.md`](DEKSTOP-DOC.md)**.

---

## 1. Hubungan Ekosistem 4 Repository (End-to-End Pipeline)

Proyek ini terhubung langsung dengan 3 repository lain pada akun GitHub **`@bintang-r`** membentuk alur pengolahan citra digital yang terverifikasi dari data mentah hingga aplikasi desktop:

![Arsitektur End-to-End Ekosistem 4 Repository](docs/charts/08_pipeline_ekosistem_4_repo.png)

| Tahap | Repository GitHub | Peran & Output Terverifikasi |
| :-: | :--- | :--- |
| **1** | [`bintang-r/seleksi-dataset-daun-padi`](https://github.com/bintang-r/seleksi-dataset-daun-padi) | **Pembersihan Awal & Penyeimbangan 1:1** — Seleksi blur awal berbasis Laplacian serta penyeimbangan jumlah citra `Berpenyakit` vs `Sehat`. |
| **2** | [`bintang-r/pcd-multimetric-blur-filter-laplacian-tenengrad-fft-coherence`](https://github.com/bintang-r/pcd-multimetric-blur-filter-laplacian-tenengrad-fft-coherence) | **Filterisasi Multi-Metrik 6-Metrik & Deduplikasi** — Menyeleksi **44.846 citra** menggunakan Variance of Laplacian, Tenengrad Sobel, ROI Patch Top-25%, Structure Tensor Coherence, Lap/Ten Ratio, 2D FFT High-Frequency Energy, Center-ROI Back-Focus Guard, serta Deduplikasi **MD5 + 64-bit Perceptual dHash**. Menolak **25.681 citra** (17.238 duplikat hemat 3.131,68 MB, 6.743 motion blur, 1.690 blur parah, 9 pencahayaan ekstrem, 1 korup) dan meloloskan **19.165 citra bersih** (`13.049` Tajam + `6.116` Soft Jelas) ke `hasil_seleksi.zip`. |
| **3** | [`bintang-r/klasifikasi-daun-padi-notebook`](https://github.com/bintang-r/klasifikasi-daun-padi-notebook) | **Notebook Analisis MobileNetV2 + Naive Bayes (Google Colab)** — Mengekstrak **1.280 fitur** dari `19.165` citra (`hasil_seleksi.zip`), membandingkan 7 varian Naive Bayes, melakukan tuning `var_smoothing`, 5-Fold CV, kalibrasi HSV & OOD Gate, lalu mengekspor **`rust_desktop_bundle.zip`** (`mobilenetv2_features.onnx`, `naive_bayes_model.json`, `evaluation_report.json`). |
| **4** | [`bintang-r/klasifikasi-daun-padi-desktop`](https://github.com/bintang-r/klasifikasi-daun-padi-desktop) *(Repo ini)* | **OryzaLab Desktop App (Rust Tauri v2)** — Mengonsumsi `rust_desktop_bundle.zip` secara native melalui `tract-onnx` untuk inspeksi **Foto, Video, & Kamera Real-Time**, estimasi keparahan HSV, OOD Gate, historis persisten, dan dashboard evaluasi interaktif. |

![Ringkasan Hasil Filterisasi dan Performa Test Set](docs/charts/09_ringkasan_filterisasi_dan_performa.png)

---

## 2. Tampilan Aplikasi Desktop (Screenshots)

| Inspeksi Langsung (Foto + Probabilitas + HSV + OOD) | Overlay Masker Bercak HSV & Spektrum MobileNetV2 |
| :---: | :---: |
| ![Inspeksi Hasil](docs/screenshots/03_inspeksi_hasil_klasifikasi.png) | ![Overlay Bercak HSV](docs/screenshots/09_inspeksi_overlay_hsv.png) |

| Historis Analisis Persisten | Dashboard Evaluasi & Grafik (Ringkasan) |
| :---: | :---: |
| ![Historis Analisis](docs/screenshots/02_historis_analisis.png) | ![Evaluasi Overview](docs/screenshots/05_evaluasi_overview.png) |

| Heatmap Confusion Matrix & Kalibrasi HSV | Kurva ROC-AUC, PCA 2D, & Kalibrasi OOD |
| :---: | :---: |
| ![Evaluasi Matrix](docs/screenshots/06_evaluasi_matrix.png) | ![Evaluasi Curves](docs/screenshots/07_evaluasi_curves.png) |

| Arsitektur Model & Muat Bundle ZIP |
| :---: |
| ![Arsitektur dan Model](docs/screenshots/08_arsitektur_dan_model.png) |

---

## 3. Cara Kerja & Rumus Matematika yang Digunakan

Seluruh proses inferensi di `src-tauri/src/classifier.rs` dan `src-tauri/src/engine.rs` mengeksekusi persamaan matematis yang **identik secara numerik** (`selisih < 1e-6`) dengan implementasi Python/PyTorch/scikit-learn di Google Colab:

### A. Pra-pemrosesan & Normalisasi ImageNet
Citra input RGB diubah ukurannya secara bilinear (*Triangle filter*) ke $224 \times 224$ piksel, diubah ke rentang $[0, 1]$, lalu dinormalisasi per kanal warna $(R, G, B)$ ke tensor `NCHW` $(1, 3, 224, 224)$:

$$x_{\text{norm}, c} = \frac{\frac{I_c}{255.0} - \mu_c}{\sigma_c}, \quad \mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$

### B. Ekstraksi Fitur MobileNetV2 (ONNX)
Tensor $(1, 3, 224, 224)$ diproses oleh `mobilenetv2_features.onnx` melalui `tract-onnx` menghasilkan vektor fitur *Global Average Pooling* berdimensi $D = 1.280$:

$$\mathbf{f} = \text{MobileNetV2}_{\text{GAP}}(X) \in \mathbb{R}^{1280}$$

### C. Standardisasi & Reduksi Dimensi PCA (64 Komponen)
Untuk mencegah *curse of dimensionality* pada estimasi varians Gaussian Naive Bayes, vektor fitur distandardisasi menggunakan `StandardScaler` pertama, diproyeksikan ke $64$ komponen utama PCA, lalu distandardisasi ulang sebelum masuk ke GaussianNB:

$$\mathbf{z}_1 = \frac{\mathbf{f} - \boldsymbol{\mu}_{\text{s1}}}{\boldsymbol{\sigma}_{\text{s1}}}, \quad \mathbf{p} = (\mathbf{z}_1 - \boldsymbol{\mu}_{\text{pca}}) \cdot W_{\text{pca}}^T \in \mathbb{R}^{64}, \quad \mathbf{z} = \frac{\mathbf{p} - \boldsymbol{\mu}_{\text{s2}}}{\boldsymbol{\sigma}_{\text{s2}}}$$

### D. Klasifikasi Gaussian Naive Bayes & Normalisasi Log-Sum-Exp
Dengan asumsi independensi kondisional antar $64$ fitur PCA dan distribusi Gaussian pada tiap kelas $C_k \in \{\text{Bercak}, \text{Blas}, \text{Hawar Daun}, \text{Hawar Pelepah}, \text{Sehat}, \text{Tungro}\}$:

$$\ln P(C_k \mid \mathbf{z}) \propto \underbrace{\ln P(C_k)}_{\text{Log-Prior}} - \frac{1}{2} \sum_{j=1}^{64} \left[ \ln(2\pi \sigma_{k,j}^2) + \frac{(z_j - \mu_{k,j})^2}{\sigma_{k,j}^2} \right]$$

Agar probabilitas akhir seluruh 6 kelas berjumlah tepat $100\%$ tanpa *numerical underflow*, digunakan trik **Log-Sum-Exp** (dengan $L_k = \ln P(C_k) + \ln P(\mathbf{z} \mid C_k)$ dan $M = \max_c L_c$):

$$P(C_k \mid \mathbf{z}) = \frac{\exp(L_k - M)}{\sum_{c=1}^{6} \exp(L_c - M)} \times 100\%$$

### E. Gerbang Penolak Objek Non-Daun Padi (OOD Gate 3-Sinyal + HSV)
Untuk menolak objek acak (wajah, ruangan, meja), citra harus lolos **4 syarat ambang batas** yang dikalibrasi pada persentil ke-1,5% Validation Set:

1. **Cosine Similarity terhadap Centroid Kelas Terdekat:**
   $$\text{CosSim}(\mathbf{f}, \mathbf{c}_k) = \frac{\mathbf{f} \cdot \mathbf{c}_k}{\|\mathbf{f}\|_2 \, \|\mathbf{c}_k\|_2} \ge 0.6501$$
2. **Max Log-Likelihood GaussianNB:** $\max_k \ln P(\mathbf{z} \mid C_k) \ge -205.25$
3. **Jarak RMS Mahalanobis Minimum:**
   $$\text{RMS}_{\text{Mahalanobis}}(k) = \sqrt{\frac{1}{64} \sum_{j=1}^{64} \frac{(z_j - \mu_{k,j})^2}{\sigma_{k,j}^2}} \le 1.4055$$
4. **Proporsi Piksel Daun HSV:** $\text{LeafRatio}_{\text{HSV}} \ge 5.0\%$

### F. Estimasi Tingkat Keparahan Daun & Masking Merah (HSV)
Setiap piksel pada citra $224 \times 224$ dikonversi dari RGB ke ruang warna **HSV** ($H \in [0^\circ, 360^\circ], S \in [0, 1], V \in [0, 1]$) untuk memisahkan piksel **Hijau Sehat**, **Lesi Kuning/Coklat**, dan **Lesi Nekrosis Gelap**:

$$\text{Keparahan (\%)} = \frac{N_{\text{lesi}}}{N_{\text{hijau}} + N_{\text{lesi}}} \times 100\%, \quad \text{Proporsi Daun (\%)} = \frac{N_{\text{hijau}} + N_{\text{lesi}}}{224 \times 224} \times 100\%$$

Kategori: **Ringan** ($< 10\%$), **Sedang** ($10\% \le \text{skor} < 30\%$), **Berat** ($\ge 30\%$).

---

## 4. Grafik Hasil Analisis & Evaluasi Model

Seluruh grafik resolusi tinggi dari Google Colab (`plots/` pada `output_klasifikasi_padi.zip`) tersimpan di [`docs/charts/`](docs/charts/):

| Distribusi Dataset (`19.165` Citra) | Kalibrasi Keparahan HSV per Kelas |
| :---: | :---: |
| ![Distribusi Dataset](docs/charts/01_distribusi_dataset.png) | ![Kalibrasi HSV](docs/charts/03_kalibrasi_hsv_keparahan.png) |

| Perbandingan 7 Model & Tuning `var_smoothing` | Confusion Matrix Test Set (`2.875` Citra) |
| :---: | :---: |
| ![Perbandingan Model](docs/charts/04_perbandingan_model_dan_tuning.png) | ![Confusion Matrix](docs/charts/05_confusion_matrix.png) |

| Kurva ROC-AUC (`0.8511`) & Proyeksi PCA 2D | Kalibrasi OOD Detector (Non-Padi 100% Ditolak) |
| :---: | :---: |
| ![ROC dan PCA 2D](docs/charts/06_roc_dan_pca2d.png) | ![Kalibrasi OOD](docs/charts/07_kalibrasi_ood_bukan_padi.png) |

---

## 5. Sampel Citra Uji (`Downloads` & `Dataset Citra Digital`)

Sampel gambar uji dari folder `Downloads` (12 citra) serta sampel representatif dari `Dataset Citra Digital` (10 citra per kelas/status) disertakan pada [`docs/sample_images/`](docs/sample_images/) untuk pengujian ulang di aplikasi desktop.

---

## 6. Menjalankan & Menguji di Lokal

```bash
# Install dependensi frontend
pnpm install

# Jalankan aplikasi desktop (Mode Development)
pnpm tauri dev

# Build installer / executable standalone (.exe)
pnpm tauri build
```

### Pengujian Paritas Numerik (Rust vs Google Colab)
```bash
cd src-tauri
cargo test
```
Hasil pengujian terverifikasi (`3 passed; 0 failed`):
- `test_history_store_add_persist_delete` — ok
- `test_colab_verification_sample_parity` — ok (selisih `< 1e-6` vs Google Colab)
- `test_onnx_mobilenetv2_inference_and_ood_reject_non_leaf` — ok
