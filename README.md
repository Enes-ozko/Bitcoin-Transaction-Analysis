# ₿ Bitcoin Transaction Analysis (ML)

> **Context:** Big Data & Machine Learning Module.
> **Goal:** Analyze Bitcoin blockchain logs to cluster transaction types and predict fees using Supervised and Unsupervised Learning.
> **Dataset:** Real Bitcoin transaction history (Input/Output values, Fees).

## 📊 Project Overview
This project applies Data Mining techniques to a financial dataset to uncover patterns in cryptocurrency usage.
We explored two main approaches:

### 1. Unsupervised Learning: Clustering (K-Means)
**Objective:** Segment transactions into distinct categories based on behavior without predefined labels.
* **Algorithm:** K-Means Clustering.
* **Features Used:** Input value vs. Output value.
* **Result:** Identification of "Whale" movements vs. Micro-transactions.

### 2. Supervised Learning: Prediction (Decision Tree)
**Objective:** Predict the **Transaction Fee** based on the transaction characteristics.
* **Algorithm:** Decision Tree Regressor.
* **Target Variable:** `Fee`.
* **Predictors:** `Input_value`, `Output_value`.
* **Performance:** The model learns the correlation between the volume of Bitcoin moved and the network fee required.

## 🛠️ Tech Stack
* **Python:** Core language.
* **Pandas:** Data manipulation and cleaning of CSV logs.
* **Scikit-Learn:** Implementation of K-Means and Decision Trees.
* **Matplotlib:** Visualization of clusters and regression lines.
