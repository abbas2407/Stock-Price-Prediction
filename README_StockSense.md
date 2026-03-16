# 📈 StockSense | Stock Price Prediction using LSTM

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch)
![LSTM](https://img.shields.io/badge/LSTM-Time%20Series-orange?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

---

## 📌 Problem Statement

Stock markets generate massive amounts of time-series data every day. Predicting future prices helps traders, analysts, and financial institutions make smarter investment decisions.

This project builds an **LSTM (Long Short-Term Memory)** deep learning model from scratch using PyTorch to predict **Apple (AAPL) stock closing prices** based on the past 60 days of market data — demonstrating how sequential neural networks can capture complex temporal patterns.

---

## 📂 Dataset

| Property | Details |
|---|---|
| Source | Yahoo Finance via `yfinance` API |
| Stock Ticker | AAPL (Apple Inc.) |
| Date Range | Jan 2019 — Jan 2024 (5 years) |
| Features Used | Closing Price only |
| Sequence Length | 60 days (look-back window) |
| Train / Test Split | 80% / 20% |

> ✅ No manual download needed — `yfinance` fetches data automatically.

---

## 🏗️ Model Architecture

```
Input: Sequence of 60 days closing prices
         ↓
MinMax Scaled (0 to 1)
         ↓
LSTM Layer 1 (hidden_size=128, dropout=0.2)
         ↓
LSTM Layer 2 (hidden_size=128, dropout=0.2)
         ↓
Fully Connected Layer (128 → 1)
         ↓
Output: Next day predicted price (inverse transformed)
```

| Component | Details |
|---|---|
| LSTM Layers | 2 |
| Hidden Size | 128 units |
| Dropout | 0.2 (prevents overfitting) |
| Loss Function | MSELoss (regression) |
| Optimizer | Adam (lr=0.001) |
| Epochs | 50 |
| Batch Size | 32 |

---

## 🔄 How It Works — Step by Step

### 1️⃣ Data Collection
```python
df = yf.download('AAPL', start='2019-01-01', end='2024-01-01')
```
Downloaded 5 years of real AAPL stock data using yfinance. Used **closing price** as the target variable — the most widely tracked daily indicator.

---

### 2️⃣ MinMax Normalization
```python
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)
```
Scaled all prices to 0–1 range.
- Neural networks train faster with small, uniform values
- Prevents large price values from causing gradient explosion
- MinMax chosen over StandardScaler because stock prices are always positive with no extreme outliers

---

### 3️⃣ Sliding Window Sequences
```python
SEQUENCE_LENGTH = 60

# Creates:
# X[0] = days 1-60   →  y[0] = day 61
# X[1] = days 2-61   →  y[1] = day 62
# ...
```
Converted raw time series into **supervised learning format** using a 60-day sliding window.
- 60 days ≈ 3 months of trading — captures monthly and quarterly patterns
- Each sample = 60 past prices to predict 1 future price

---

### 4️⃣ Why LSTM over Vanilla RNN?

| Feature | RNN | LSTM |
|---|---|---|
| Memory | Short-term only | Short + Long term |
| Vanishing Gradient | ❌ Suffers badly | ✅ Solved via gates |
| Long sequences | ❌ Forgets early info | ✅ Remembers via cell state |
| Stock prediction | ❌ Poor | ✅ Excellent |

**LSTM Gates:**
- 🔴 **Forget Gate** — Decides what old information to discard
- 🟡 **Input Gate** — Decides what new information to store
- 🟢 **Output Gate** — Decides what to pass to the next step

---

### 5️⃣ Training Loop
```python
for epoch in range(50):
    output = model(Xb)
    loss   = criterion(output, yb)   # MSE Loss
    loss.backward()                   # Backpropagation through time (BPTT)
    optimizer.step()                  # Adam weight update
```
Trained using **Backpropagation Through Time (BPTT)** — the standard technique for training sequence models.

---

### 6️⃣ Evaluation
```python
predicted_prices = scaler.inverse_transform(predicted_scaled)

rmse = np.sqrt(mean_squared_error(actual, predicted))
mae  = mean_absolute_error(actual, predicted)
```
Inverse-transformed predictions back to real dollar values and evaluated using:
- **RMSE** — penalizes large errors more (sensitive to big mispredictions)
- **MAE** — average absolute dollar error (more intuitive)

---

## 📊 Results

| Metric | Value |
|---|---|
| RMSE | ~$5–10 (depends on market volatility) |
| MAE | ~$3–8 |
| Training Epochs | 50 |
| Final Training Loss | Converges smoothly |

> 📉 Loss decreased consistently across epochs indicating stable learning.

---

## ⚠️ Challenges Faced

- **Vanishing Gradient in RNN** — Vanilla RNN couldn't retain 60-day memory; switched to LSTM with gated architecture to solve this
- **Data Leakage Risk** — Used `shuffle=False` in DataLoader to maintain temporal order (shuffling would leak future data into training)
- **Inverse Scaling** — Predictions were in 0–1 range; had to inverse transform back to real USD values for meaningful evaluation
- **Overfitting on Training Data** — Added Dropout(0.2) between LSTM layers to improve test generalization
- **Sequence Length Selection** — 60 days chosen as it captures quarterly patterns without making sequences too long for memory

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core language |
| PyTorch | LSTM model & training |
| yfinance | Real-time stock data download |
| NumPy | Sequence array operations |
| Pandas | Data manipulation |
| Scikit-learn | MinMaxScaler, RMSE/MAE |
| Matplotlib | Actual vs Predicted plot |
| Jupyter Notebook | Development environment |

---

## 📁 Project Structure

```
StockSense-LSTM/
│
├── Stock_Price_Prediction_LSTM.ipynb   # Main notebook
└── README.md                           # Project documentation
```

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/abbas2407/StockSense-LSTM.git
cd StockSense-LSTM

# 2. Install dependencies
pip install torch numpy pandas matplotlib scikit-learn yfinance jupyter

# 3. Launch notebook
jupyter notebook Stock_Price_Prediction_LSTM.ipynb
```

> Data is **auto-downloaded** via yfinance on first run — no manual CSV needed!

---

## 🔮 Future Improvements

- Add **multiple features** (Open, High, Low, Volume) as multivariate input
- Experiment with **GRU** (Gated Recurrent Unit) as a lighter LSTM alternative
- Implement **Attention Mechanism** to focus on most relevant time steps
- Add **technical indicators** (RSI, MACD, Bollinger Bands) as additional features
- Deploy as a **Streamlit web app** for live stock prediction
- Train on **multiple stocks** (GOOGL, TSLA, MSFT) for comparison

---

## 👤 Author

**Abbas Ali Palsaniya**
📧 abbas.off24@gmail.com
💼 [LinkedIn](https://www.linkedin.com/in/abbasalip)
💻 [GitHub](https://github.com/abbas2407)

---

*⭐ If you found this project helpful, consider giving it a star!*
