# 📈 Peningkatan Akurasi Clustering Volatilitas Kripto Menggunakan Deep Convolutional Autoencoder (CAE)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?logo=TensorFlow&logoColor=white)](https://tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

## 📌 Deskripsi Proyek
Proyek ini mengusulkan pendekatan *Unsupervised Deep Learning* untuk mengelompokkan (*clustering*) 100 mata uang kripto teratas berdasarkan pola volatilitas harian mereka selama 365 hari terakhir. Karena pergerakan harga aset kripto memiliki dimensi temporal yang kompleks dan rentan terhadap *noise*, algoritma tradisional seringkali kesulitan menangkap pola intinya. 

Oleh karena itu, proyek ini menggunakan **Deep Convolutional Autoencoder (CAE)** menggunakan layer `Conv1D` untuk mengekstraksi fitur laten dari runtun waktu (*time series*) sebelum mengelompokkannya, sehingga menghasilkan klasterisasi yang lebih tangguh dan akurat.

## 📊 Dataset
Data yang digunakan dalam penelitian ini bersumber dari Kaggle: **[Top 100 Cryptocurrencies Daily Price Data 2025](https://www.kaggle.com/datasets/mihikaajayjadhav/top-100-cryptocurrencies-daily-price-data-2025)**.
* **Jumlah Sampel:** 100 koin mata uang kripto
* **Panjang Waktu (Time Steps):** 364 hari observasi fitur (`daily_return`)
* **Shape Input Model:** `(100, 364, 1)`

## ⚙️ Alur Kerja & Metodologi

### 1. Data Preprocessing
* Transformasi kolom `price` menjadi persentase perubahan harian (`daily_return`).
* Melakukan *Pivot* dan *Transpose* data menjadi bentuk metrik `(Koin x Hari)`.
* Normalisasi data menggunakan `MinMaxScaler(feature_range=(0, 1))` agar model *deep learning* dapat konvergen dengan stabil.

### 2. Arsitektur Model (Deep CAE)
Model Autoencoder dibangun untuk merekonstruksi runtun waktu (*unsupervised*). Fitur terkompresi dari bagian *Encoder* digunakan sebagai representasi koin.
* **Encoder:** Menggunakan layer `Conv1D` (Filter 32 & 16) dengan aktivasi ReLU dan `MaxPooling1D` untuk memadatkan dimensi waktu dan mengekstraksi pola volatilitas.
* **Decoder:** Menggunakan layer `Conv1D` dan `UpSampling1D` untuk merestorasi fitur yang telah dikompresi kembali ke dimensi asal (`364`).
* **Kompilasi:** Optimizer `Adam` dengan *Loss Function* `Mean Squared Error (MSE)`. Model dilatih selama 50 *epochs*.

### 3. Clustering
Setelah model Autoencoder berhasil merangkum ciri khas setiap koin tanpa kehilangan pola utama (reduksi dimensi), data hasil ekstraksi tersebut dikelompokkan ke dalam 4 *cluster* berbeda.

## 🚀 Hasil Clustering
Mata uang kripto berhasil disegmentasi menjadi 4 kelompok utama berdasarkan tingkat dan karakteristik volatilitas hariannya:

* **🟢 Cluster 0 (19 Koin):** Termasuk Cardano, Ripple, Filecoin, Canton-network, Dai.
* **🔵 Cluster 1 (29 Koin):** Termasuk Aptos, Litecoin, Monero, Avalanche-2, Ethereum-classic, Polkadot.
* **🟡 Cluster 2 (6 Koin):** Kelompok aset khusus termasuk OKB, Whitebit, Aster-2.
* **🔴 Cluster 3 (46 Koin):** Kelompok aset mayoritas termasuk Aave, Algorand.

## 🛠️ Cara Menjalankan Proyek (*How to Run*)
1. Clone repositori ini:
   ```bash
   git clone [https://github.com/username-kamu/nama-repo-kamu.git](https://github.com/username-kamu/nama-repo-kamu.git)
