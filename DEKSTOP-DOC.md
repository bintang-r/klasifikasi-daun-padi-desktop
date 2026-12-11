# DEKSTOP-DOC — Dokumentasi Visual & Panduan Lengkap Fitur OryzaLab Desktop

Dokumen ini menjelaskan secara rinci seluruh bagian antarmuka aplikasi desktop **OryzaLab** (`bintang-r/klasifikasi-daun-padi-desktop`), termasuk **penandaan border merah bernomor** pada setiap tangkapan layar, arti label grafik, kolom tabel, serta makna angka-angka yang ditampilkan.

---

## Daftar Isi
1. [Halaman 1 — Inspeksi Langsung (Foto, Video, & Kamera Real-Time)](#1-halaman-1--inspeksi-langsung)
2. [Halaman 2 — Historis Analisis Persisten](#2-halaman-2--historis-analisis-persisten)
3. [Halaman 3A — Evaluasi Dataset & Perbandingan Model (Ringkasan)](#3-halaman-3a--evaluasi-dataset--perbandingan-model)
4. [Halaman 3B — Heatmap Confusion Matrix & Kalibrasi HSV](#4-halaman-3b--heatmap-confusion-matrix--kalibrasi-hsv)
5. [Halaman 3C — Kurva ROC-AUC, Proyeksi PCA 2D, & Kalibrasi OOD](#5-halaman-3c--kurva-roc-auc-proyeksi-pca-2d--kalibrasi-ood)
6. [Halaman 4 — Arsitektur Model & Pembaruan Bundle Artefak](#6-halaman-4--arsitektur-model--pembaruan-bundle-artefak)

---

## 1. Halaman 1 — Inspeksi Langsung

![Inspeksi Langsung dengan Penandaan Border Merah](docs/screenshots/annotated/annotated_01_inspeksi_hasil.png)

### Penjelasan Bagian & Angka (Sesuai Nomor Border Merah)

| No | Bagian Antarmuka | Fungsi & Penjelasan Label / Angka |
| :-: | :--- | :--- |
| **[1]** | **Tab Mode Input (`Foto`, `Video`, `Kamera real-time`)** | Memilih sumber citra yang dianalisis:<br>• **Foto:** unggah JPG/PNG/WebP/BMP.<br>• **Video:** putar video MP4/WebM dan klasifikasi otomatis tiap frame + *Timeline Probabilitas Live*.<br>• **Kamera real-time:** akses webcam laptop secara langsung untuk deteksi daun padi live. |
| **[2]** | **Kontrol Filter OOD & Overlay HSV** | • **Filter daun padi (OOD):** mengaktifkan/mematikan gerbang penolak objek non-daun padi (wajah, meja, ruangan).<br>• **Overlay bercak HSV:** menimpa gambar asli dengan *masking* warna **merah** pada piksel lesi/bercak/kuning/nekrosis yang terdeteksi. |
| **[3]** | **Panel Spesimen Foto Daun** | Menampilkan gambar yang dianalisis beserta:<br>• **Badge kiri atas (`Bercak — 76.0%`):** kelas prediksi tertinggi dan keyakinan probabilitasnya.<br>• **Badge kanan atas (`201.2 ms`):** total waktu inferensi *end-to-end* di Rust (`preprocess + ONNX + Naive Bayes + HSV`). |
| **[4]** | **Kartu Prediksi Utama & Distribusi 6 Kelas** | Menampilkan diagnosis utama, catatan agronomis penyakit, dan bar probabilitas seluruh 6 kelas (`Bercak`, `Hawar Pelepah`, `Blas`, `Hawar Daun`, `Sehat`, `Tungro`) yang **selalu berjumlah 100%** hasil normalisasi *Log-Sum-Exp Softmax*. |
| **[5]** | **Estimasi Tingkat Keparahan Daun (HSV)** | Mengukur proporsi luas bercak terhadap luas daun:<br>• **Badge Status (`Ringan` / `Sedang` / `Berat`):** ambang kategori keparahan (`<10%` Ringan, `10%–30%` Sedang, `>30%` Berat).<br>• **Luas bercak (`53.6%`):** rasio piksel bercak/kuning/nekrosis dibagi total piksel daun.<br>• **Proporsi daun (`80.0%`):** persentase area gambar yang terdeteksi sebagai daun padi (hijau + lesi).<br>• **Waktu inferensi (`201.2 ms`):** latensi total pemrosesan 1 spesimen. |
| **[6]** | **Grafik Analisis MobileNetV2 & Naive Bayes** | Memiliki 3 sub-tab grafik interaktif:<br>• **Tab `Naive Bayes`:** (kiri) Bar chart **Distribusi Probabilitas (%)**; (kanan) Grouped bar **Skor Log-Likelihood vs Joint Log-Posterior** per kelas — semakin tinggi (mendekati `0`, kurang negatif), semakin cocok fitur citra dengan distribusi Gaussian kelas tersebut.<br>• **Tab `MobileNetV2 & HSV`:** Spektrum rata-rata 1.280 fitur MobileNetV2 dalam 16 grup kanal + Top 8 kanal paling aktif + komposisi piksel daun HSV (Hijau Sehat vs Lesi vs Latar).<br>• **Tab `Confusion Matrix`:** Konteks Confusion Matrix Test Set yang menyorot baris kelas terprediksi agar pengguna tahu tingkat ketepatan historis kelas tersebut. |
| **[7]** | **Perhitungan Gaussian Naive Bayes & OOD Gate** | Menampilkan **4 metrik penentu gerbang OOD** beserta ambang batas kalibrasi (`persentil ke-1.5% Validation Set`):<br>• **Cosine similarity daun padi (`0.7094`, Batas `≥ 0.650`):** kemiripan sudut vektor fitur 1.280-dim terhadap centroid kelas terdekat.<br>• **Max log-likelihood (`-200.30`, Batas `≥ -205.3`):** kerapatan probabilitas log Gaussian tertinggi.<br>• **RMS Mahalanobis (`1.349`, Batas `≤ 1.41`):** jarak terstandar terhadap varians fitur kelas.<br>• **Proporsi piksel daun HSV (`80.0%`, Batas `≥ 5.0%`):** memastikan objek memiliki warna vegetasi/lesi daun.<br>*(Klik **Sembunyikan/Tampilkan tabel** untuk melihat tabel step-by-step `Prior`, `Log-Prior`, `Log-Likelihood`, `Joint Log-Posterior`, `Mahalanobis RMS`, `Cosine Sim`, dan `Probabilitas (%)` untuk ke-6 kelas).* |

### 1B. Visualisasi Overlay Bercak HSV & Spektrum Fitur MobileNetV2

![Overlay Bercak HSV dengan Penandaan Border Merah](docs/screenshots/annotated/annotated_07_overlay_hsv.png)

| No | Bagian Antarmuka | Fungsi & Penjelasan Label / Angka |
| :-: | :--- | :--- |
| **[1]** | **Toggle `Overlay bercak HSV` Aktif** | Mengaktifkan mode visualisasi *masking* area lesi pada citra $224 \times 224$. |
| **[2]** | **Masker Merah Area Bercak/Lesi** | Piksel yang masuk rentang HSV kuning/coklat atau nekrosis gelap dicampur dengan warna merah (`0.45 * RGB + 0.55 * (235, 50, 50)`) sehingga area terinfeksi terlihat kontras. |
| **[3]** | **Kartu Keparahan HSV (`53.6%` — `Berat`)** | Menunjukkan persentase piksel merah (lesi) terhadap total piksel daun (`80.0%` area gambar). |
| **[4]** | **Tab Grafik `MobileNetV2 & HSV`** | • **Kiri:** *Spektrum aktivasi 1.280 fitur MobileNetV2 (16 grup)* — rata-rata aktivasi ReLU6 tiap 80 kanal fitur.<br>• **Kanan:** *Komposisi area piksel daun (HSV)* — grafik donut perbandingan piksel **Hijau Sehat**, **Lesi/Bercak**, dan **Latar Belakang**. |

---

## 2. Halaman 2 — Historis Analisis Persisten

![Historis Analisis dengan Penandaan Border Merah](docs/screenshots/annotated/annotated_02_historis.png)

### Penjelasan Bagian & Angka (Sesuai Nomor Border Merah)

| No | Bagian Antarmuka | Fungsi & Penjelasan Label / Angka |
| :-: | :--- | :--- |
| **[1]** | **Tombol `Hapus semua historis`** | Menghapus seluruh riwayat tersimpan di `%LOCALAPPDATA%\id.bintangr.oryzalab.padi\history\inspection_history.json` sekaligus memperbarui UI. |
| **[2]** | **Kartu Ringkasan Historis Inspeksi** | 4 metrik agregat seluruh sesi:<br>• **Total tersimpan (`7`):** jumlah foto + snapshot video/kamera yang tersimpan permanen di disk.<br>• **Terdeteksi penyakit (`7`):** jumlah spesimen yang masuk salah satu dari 5 kelas penyakit.<br>• **Daun sehat (`0`):** jumlah spesimen terklasifikasi `Sehat`.<br>• **Non-padi ditolak OOD (`0`):** jumlah objek bukan daun padi yang ditolak oleh OOD Gate. |
| **[3]** | **Grafik Distribusi Hasil Klasifikasi Historis** | Bar chart jumlah kemunculan tiap kelas dari seluruh item historis (pada contoh: `Bercak: 3`, `Hawar Daun: 1`, `Hawar Pelepah: 3`). |
| **[4]** | **Filter Kelas & Daftar Riwayat Persisten** | Filter cepat (`Semua`, `Bercak`, `Hawar Daun`, `Hawar Pelepah`, dst.) dan daftar item berurutan terbaru lengkap dengan thumbnail, nama file/timestamp video, mode sumber (`Foto`/`Video`/`Kamera`), dan tombol hapus per item (`×`). |
| **[5]** | **Panel Pratinjau Detail Item Terpilih** | Menampilkan pratinjau penuh item yang diklik, toggle **Overlay HSV**, tombol **Buka di Inspeksi** (memuat ulang seluruh hasil + grafik ke halaman Inspeksi Langsung), serta rincian probabilitas kelasnya. |

---

## 3. Halaman 3A — Evaluasi Dataset & Perbandingan Model

![Evaluasi Overview dengan Penandaan Border Merah](docs/screenshots/annotated/annotated_03_evaluasi_overview.png)

### Penjelasan Bagian & Angka (Sesuai Nomor Border Merah)

| No | Bagian Antarmuka | Fungsi & Penjelasan Label / Angka |
| :-: | :--- | :--- |
| **[1]** | **Sub-tab Evaluasi** | Navigasi antar 3 tampilan analitik dari `evaluation_report.json`: **Ringkasan dan model**, **Confusion matrix**, dan **ROC, PCA 2D, dan OOD**. |
| **[2]** | **6 Kartu KPI Utama** | Ringkasan performa model dari pelatihan Google Colab:<br>• **Total dataset citra (`19.165`):** total citra bersih hasil filterisasi (`Train 13.415 / Val 2.875 / Test 2.875`).<br>• **Akurasi Test Set (`57.39%`):** proporsi prediksi benar pada 2.875 citra uji dengan **95% Bootstrap CI `55.6%–59.2%`**.<br>• **Macro F1-Score (`55.12%`):** rata-rata F1 seimbang antar 6 kelas (`Weighted F1: 54.82%`).<br>• **Macro ROC-AUC (`0.8511`):** kemampuan diskriminasi probabilitas *One-vs-Rest* 6 kelas (skala `0.5` acak s.d. `1.0` sempurna).<br>• **5-Fold CV Akurasi (`55.81% ± 0.70%`):** rata-rata akurasi lintas 5 lipatan data latih yang sangat stabil.<br>• **Penolakan Non-Padi OOD (`100%`):** seluruh sampel OOD sintetis ditolak sambil mempertahankan **97.2%** daun padi asli. |
| **[3]** | **Grafik Distribusi Jumlah Citra per Kelas** | Jumlah citra bersih per kelas dari `hasil_seleksi.zip`: `Bercak (2.102)`, `Blas (4.596)`, `Hawar Daun (2.246)`, `Hawar Pelepah (1.282)`, `Sehat (6.257)`, `Tungro (2.682)`. |
| **[4]** | **Grafik Perbandingan 7 Varian Gaussian Naive Bayes** | Membandingkan **Validation Accuracy (%)** (hijau) vs **Validation Macro F1 (%)** (oranye) dari 7 eksperimen: `Baseline Majority (32.66%)`, `GaussianNB Raw 1280 (47.65%)`, `StandardScaler + GNB (47.65%)`, **`StandardScaler + PCA(64) + GNB (53.81% — Terpilih)`**, `PCA(128) (50.57%)`, `PCA(256) (48.17%)`, `PCA(384) (45.22%)`. |
| **[5]** | **Kurva Tuning Regularisasi `var_smoothing`** | Pengaruh parameter `var_smoothing` ($10^{-9}$ s.d. $10^{-1}$) terhadap Macro F1 pada Train vs Validation. Titik puncak validasi dicapai pada **`var_smoothing = 1e-2`**. |
| **[6]** | **Tabel Perbandingan Lengkap (Validation Set)** | Tabel metrik lengkap (`Train Acc`, `Val Acc`, `Macro F1`, `Weighted F1`, `Overfit Gap`, `Fit Time`). Baris berlatar hijau menandakan arsitektur pemenang yang diekspor ke desktop. |

---

## 4. Halaman 3B — Heatmap Confusion Matrix & Kalibrasi HSV

![Evaluasi Matrix dengan Penandaan Border Merah](docs/screenshots/annotated/annotated_04_evaluasi_matrix.png)

### Penjelasan Bagian & Angka (Sesuai Nomor Border Merah)

| No | Bagian Antarmuka | Fungsi & Penjelasan Label / Angka |
| :-: | :--- | :--- |
| **[1]** | **Toggle `Persentase (%)` vs `Jumlah sampel`** | Mengubah tampilan sel matriks antara persentase per baris aktual (total baris = `100%`) atau jumlah absolut citra pada Test Set (`2.875` citra). |
| **[2]** | **Heatmap Confusion Matrix 6×6** | Baris = kelas aktual, Kolom = kelas prediksi:<br>• **Diagonal hijau:** tingkat prediksi benar (*recall*), tertinggi pada `Sehat (86.6%)`, `Hawar Pelepah (74.5%)`, `Tungro (57.5%)`, dan `Hawar Daun (51.3%)`.<br>• **Sel merah di luar diagonal:** pola kesalahan utama (mis. `Blas` dan `Bercak` yang bercak awalnya mirip daun `Sehat`). |
| **[3]** | **Tabel Metrik Klasifikasi Per Kelas (Test Set)** | Rincian `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, dan `Support` (jumlah citra uji) tiap kelas:<br>• `Hawar Pelepah`: Precision `63.56%`, Recall `74.48%`, F1 `68.58%`, AUC **`0.9690`**, Support `192`.<br>• `Sehat`: Precision `53.10%`, Recall `86.58%`, F1 `65.83%`, AUC `0.8504`, Support `939`.<br>• `Hawar Daun`: Precision `70.33%`, Recall `51.33%`, F1 `59.35%`, AUC `0.8443`, Support `337`.<br>• `Tungro`: Precision `58.93%`, Recall `57.46%`, F1 `58.19%`, AUC `0.8788`, Support `402`. |
| **[4]** | **Tabel Ringkasan Kalibrasi Keparahan HSV Per Kelas** | Statistik baseline luas lesi HSV pada dataset:<br>• `Tungro` memiliki rata-rata lesi tertinggi (`35.79%`, median `19.83%`) karena daun menguning menyeluruh.<br>• `Sehat` memiliki rata-rata lesi terendah (`9.49%`, median `3.25%`). |

---

## 5. Halaman 3C — Kurva ROC-AUC, Proyeksi PCA 2D, & Kalibrasi OOD

![Evaluasi Curves dengan Penandaan Border Merah](docs/screenshots/annotated/annotated_05_evaluasi_curves.png)

### Penjelasan Bagian & Angka (Sesuai Nomor Border Merah)

| No | Bagian Antarmuka | Fungsi & Penjelasan Label / Angka |
| :-: | :--- | :--- |
| **[1]** | **Kurva ROC-AUC Multi-Kelas (One-vs-Rest)** | Memplot *True Positive Rate* (sumbu Y) vs *False Positive Rate* (sumbu X) pada berbagai ambang probabilitas. Garis diagonal abu-abu adalah tebakan acak (`AUC = 0.500`). Semua 6 kelas berada jauh di atas garis acak dengan **Macro ROC-AUC = `0.8511`**. |
| **[2]** | **Proyeksi Ruang Fitur 2D PCA (MobileNetV2)** | Scatter plot sampel Test Set pada 2 komponen utama pertama: **PC1 (`12.72%` varians)** dan **PC2 (`8.58%` varians)**, memperlihatkan pengelompokan alami fitur MobileNetV2 antar kelas. |
| **[3]** | **Kartu Kalibrasi OOD Detector** | Menampilkan 4 ambang batas yang dikalibrasi otomatis pada **persentil ke-1.5% Validation Set**: `Min Cosine Similarity = 0.6501`, `Min Log-Likelihood = -205.25`, `Max RMS Mahalanobis = 1.4055`, dan `Min Rasio Area Daun HSV = 5.0%`. |

---

## 6. Halaman 4 — Arsitektur Model & Pembaruan Bundle Artefak

![Arsitektur dan Model dengan Penandaan Border Merah](docs/screenshots/annotated/annotated_06_arsitektur.png)

### Penjelasan Bagian & Angka (Sesuai Nomor Border Merah)

| No | Bagian Antarmuka | Fungsi & Penjelasan Label / Angka |
| :-: | :--- | :--- |
| **[1]** | **Tombol `Muat rust_desktop_bundle.zip baru`** | Memungkinkan pembaruan model 1-klik langsung dari UI tanpa mengompilasi ulang aplikasi Rust. |
| **[2]** | **Tabel Status Artefak Aktif** | Memverifikasi model yang sedang dimuat di memori: status aktif, nama arsitektur terpilih (`StandardScaler + PCA(64) + GNB`), backend runtime (`tract-onnx`), ukuran input (`224×224`), dimensi PCA (`64`), daftar 6 kelas, status OOD, selisih verifikasi PyTorch vs ONNX, dan direktori model aktif. |
| **[3]** | **Panel Rumus Klasifikasi & Alur Inferensi Rust** | Menampilkan ringkasan 6 tahap matematis yang dieksekusi secara *native* oleh backend Rust (`classifier.rs` & `engine.rs`) tanpa Python atau koneksi internet. |
