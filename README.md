# LSTM Autoencoder – Time Series Anomaly Detection

An end-to-end anomaly detection pipeline that generates a synthetic time series, trains an **LSTM Autoencoder** to learn normal patterns, and flags anomalous points based on reconstruction error.

## Overview

| Step | Script | Description |
|------|--------|-------------|
| 1 | `1_load_and_explore.py` | Generate synthetic time series (sine + noise) with injected anomalies and save to CSV |
| 2 | `2_preprocessing.py` | Normalize values with MinMaxScaler and create sliding-window sequences |
| 3 | `3_train_autoencoder.py` | Define and train the LSTM Autoencoder model |
| 4 | `4_threshold_and_anomaly.py` | Compute reconstruction errors, set a 95th-percentile threshold, and detect anomalies |

## Dataset

A **synthetic** dataset is generated in step 1:

- 1 000 hourly data points based on a sine wave + Gaussian noise
- Three injected anomaly regions:
  - **t = 200–209** → positive spike (+2)
  - **t = 500–509** → negative drop (−3)
  - **t = 800–804** → small spike (+1.5)

## Model Architecture

```
Input (window_size, 1)
  └─ LSTM 64 (encoder)
       └─ RepeatVector
            └─ LSTM 64 (decoder)
                 └─ TimeDistributed Dense(1) → Output
```

- **Loss:** MSE (input ≈ output for normal data)
- **Optimizer:** Adam
- **Early Stopping:** patience = 5

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the scripts in order:

```bash
python 1_load_and_explore.py
python 2_preprocessing.py
python 3_train_autoencoder.py
python 4_threshold_and_anomaly.py
```

Results are saved to `anomaly_results.csv`.

## Project Structure

```
├── 1_load_and_explore.py       # Data generation & visualization
├── 2_preprocessing.py          # Normalization & windowing
├── 3_train_autoencoder.py      # Model training
├── 4_threshold_and_anomaly.py  # Anomaly detection & evaluation
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- TensorFlow 2.x
- NumPy, Pandas, Matplotlib, scikit-learn, joblib
