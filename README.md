# 🛠️ Industrial Sentinel: Multi-Model Anomaly Detection Pipeline

## 📌 Project Overview
In industrial IoT settings, a single sensor "out of range" doesn't always mean a machine is broken. Sometimes it’s just noise, and sometimes a "normal" value is actually an anomaly because of the *context* (e.g., high temperature at midnight).

This project implements a **Voting Ensemble** that combines statistical time-series forecasting with unsupervised machine learning to identify equipment malfunctions with high precision and low false-alarm rates.

---

## 🏗️ Data Architecture & Wrangling
The pipeline uses a simulated manufacturing dataset containing:
* **Features:** Ambient Temperature, Pressure, and Vibration readings (hourly).
* **Messiness:** 5% random data loss (Nulls) to simulate sensor dropouts.
* **Anomalies:** Injected point anomalies (sudden spikes) and contextual anomalies (pattern breaks).

**Wrangling Steps:**
1. **Imputation:** Linear interpolation to fill gaps without breaking the time-series flow.
2. **Decomposition:** Used **STL (Seasonal-Trend decomposition using Loess)** to separate the "Daily Heartbeat" from the "Noise."
3. **Scaling:** Applied `StandardScaler` to ensure distance-based models (LOF) aren't biased by units.

---

## 🔬 The 3-Tier Detection Strategy (Voting Ensemble)

To ensure reliability, we require a "Consensus" before flagging a high-confidence anomaly.

### 1. The Temporal Perspective (SARIMA)
* **Logic:** Models the mathematical rhythm of the data. 
* **Detection:** Analyzes **Residual Errors**. If the difference between the prediction and actual value exceeds $3\sigma$ (standard deviations), it is flagged as a temporal anomaly.


### 2. The Global Perspective (Isolation Forest)
* **Logic:** Uses random partitioning (Trees). Anomalies are "easier to isolate" than normal points.
* **Detection:** Excellent at catching massive, never-before-seen spikes in pressure or vibration.


### 3. The Local Perspective (Local Outlier Factor)
* **Logic:** Measures the local density deviation of a point compared to its 20 nearest neighbors.
* **Detection:** Catches "sensor drift"—values that stay within the global range but look "lonely" or unusual compared to their recent history.

---

## 📊 Visualizations & Insights

### 1. STL Decomposition
Used to peel back the layers of the data to see the underlying trend and seasonal cycles.


### 2. The Ensemble Dashboard
The final output provides a 4-panel view:
* **Panel 1-3:** Individual detections from IF, LOF, and SARIMA.
* **Panel 4 (Consensus):** Only points where **2 or more models agree**, significantly reducing false positives.


---

## 🛠️ Tech Stack
* **Core:** Python 3.x, Pandas, NumPy
* **Forecasting:** Statsmodels (SARIMA), Prophet
* **ML Models:** Scikit-Learn (Isolation Forest, LocalOutlierFactor)
* **Visualization:** Matplotlib, Seaborn

---

## 💡 Key Conclusions
* **Diversity is Strength:** Isolation Forest caught the "Big Spikes," while SARIMA caught the "Timing Errors" (e.g., high heat during a scheduled cool-down).
* **False Positive Reduction:** By using a voting threshold of $\geq 2$, we successfully filtered out 40% of the noise that individual models incorrectly flagged.

---
