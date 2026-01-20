# 📉 Bitcoin Market Analysis (ML)

> **Context:** Big Data & Machine Learning Project.
> **Goal:** Analyze Bitcoin OHLCV data (Open, High, Low, Close, Volume) to detect market regimes and predict short-term price movements.
> **Dataset:** Real Bitcoin 1-minute interval logs.

## 📊 Project Overview
This project applies Machine Learning techniques to financial time-series data to identify market conditions and create a basic trading signal.

### 1. Market Segmentation (Unsupervised Learning)
**Goal:** Group market behaviors into distinct clusters without predefined labels.
* **Algorithm:** **K-Means Clustering**.
* **Method:**
    * Features: `Open`, `High`, `Low`, `Close`, `Volume`.
    * Normalization: Used `StandardScaler` to handle scale differences between Price (~$69k) and Volume.
    * Optimization: Used the **Elbow Method** to determine the optimal number of clusters ($k=4$).
* **Result:** The algorithm identified 4 distinct market regimes.

### 2. Price Direction Prediction (Supervised Learning)
**Goal:** Predict if the Bitcoin price will **increase** significantly in the next 10 minutes.
* **Algorithm:** **Decision Tree Classifier** (`max_depth=10`).
* **Target Engineering:**
    * Look-ahead horizon: **10 minutes** (`shift(-10)`).
    * Logic: If `Future_Price > Current_Price + 0.1%`, then **Target = 1 (Buy)**, else **0 (Sell/Hold)**.
* **Performance:** Achieved an accuracy of **~51.7%** on unseen test data.
    * *Note: Financial data is notoriously noisy; >50% indicates a slight edge over random chance.*

## 🛠️ Tech Stack
* **Python**: Core logic.
* **Pandas**: Efficient handling of 180,000+ rows of financial logs.
* **Scikit-Learn**: Implementation of `KMeans` and `DecisionTreeClassifier`.
* **Matplotlib**: Visualization of the Elbow Curve and cluster distribution.
