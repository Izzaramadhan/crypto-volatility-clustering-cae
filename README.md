# 📈 Improving Crypto Volatility Clustering Accuracy Using Deep Convolutional Autoencoder (CAE)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?logo=TensorFlow&logoColor=white)](https://tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

## 📌 Project Description
This project proposes an *Unsupervised Deep Learning* approach to cluster the top 100 cryptocurrencies based on their daily volatility patterns over the past 365 days. Because the price movements of crypto assets involve complex temporal dimensions and are highly susceptible to noise, traditional algorithms often struggle to capture their underlying patterns.

To address this, the project utilizes a **Deep Convolutional Autoencoder (CAE)** with `Conv1D` layers to extract latent features from the time series data before clustering. This method significantly reduces noise and dimensional complexity, resulting in a more robust, stable, and accurate clustering performance.

## 📊 Dataset
The dataset used in this research is sourced from Kaggle: **[Top 100 Cryptocurrencies Daily Price Data 2025](https://www.kaggle.com/datasets/mihikaajayjadhav/top-100-cryptocurrencies-daily-price-data-2025)**.
* **Total Samples:** 100 cryptocurrency coins
* **Time Steps:** 364 days of feature observation (`daily_return`)
* **Model Input Shape:** `(100, 364, 1)`

## ⚙️ Workflow & Methodology

### 1. Data Preprocessing
* Transformed the raw `price` column into daily percentage changes (`daily_return`).
* Restructured the data using Pivot and Transpose to achieve a `(Coins x Days)` matrix format.
* Applied normalization using `MinMaxScaler(feature_range=(0, 1))` to ensure stable convergence during the deep learning model training.

### 2. Model Architecture (Deep CAE)
An Autoencoder model was built for time-series reconstruction (unsupervised learning). The compressed latent space from the Encoder is utilized as the primary feature representation for each coin.
* **Encoder:** Employs `Conv1D` layers (32 & 16 filters) with ReLU activation and `MaxPooling1D` to compress the temporal dimensions and extract core volatility patterns.
* **Decoder:** Utilizes `Conv1D` and `UpSampling1D` layers to reconstruct the compressed features back to their original dimension (`364`).
* **Compilation:** Compiled using the `Adam` Optimizer and `Mean Squared Error (MSE)` as the Loss Function. The model was trained for 50 epochs.

### 3. Clustering
Once the Autoencoder successfully captured the intrinsic characteristics of each coin through dimensionality reduction, the extracted latent features were grouped into 4 distinct clusters using a clustering algorithm.

## 🚀 Clustering Results
The cryptocurrencies were successfully segmented into 4 main groups based on their daily volatility levels and historical behavior:

* **🟢 Cluster 0 (19 Coins):** Includes Cardano, Ripple, Filecoin, Canton-network, Dai, etc.
* **🔵 Cluster 1 (29 Coins):** Includes Aptos, Litecoin, Monero, Avalanche-2, Ethereum-classic, Polkadot, etc.
* **🟡 Cluster 2 (6 Coins):** Specific asset group including OKB, Whitebit, Aster-2.
* **🔴 Cluster 3 (46 Koin):** Majority asset group including Aave, Algorand.

## 🛠️ How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/Izzaramadhan/crypto-volatility-clustering-cae.git](https://github.com/Izzaramadhan/crypto-volatility-clustering-cae.git)
