# ============================================================
# 4) Eşik Belirleme ve Anomali Tespiti
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model

WINDOW_SIZE = 10

# --- model ve scaler yükle ---
model  = load_model("lstm_autoencoder.h5", compile=False)
scaler = joblib.load("scaler.save")

# --- orijinal veriyi oku ve normalize et ---
df = pd.read_csv("synthetic_series.csv")
values = df["value"].values.reshape(-1, 1)
values_scaled = scaler.transform(values)


def create_sliding_windows(data, window_size):
    X = []
    for i in range(len(data) - window_size + 1):
        X.append(data[i : i + window_size])
    return np.array(X)


# --- pencerele ve tahmin yap ---
X_all  = create_sliding_windows(values_scaled, WINDOW_SIZE)
X_all  = X_all.reshape((X_all.shape[0], X_all.shape[1], 1))
X_pred = model.predict(X_all)

# --- her pencere için rekonstrüksiyon hatası (MSE) ---
mse_list = np.mean(np.square(X_all - X_pred), axis=(1, 2))

# --- eşik: hataların %95'inden büyükse anomali ---
threshold = np.percentile(mse_list, 95)
print(f"Belirlenen eşik değeri: {threshold:.6f}")

anomalies = mse_list > threshold

# --- sonuç DataFrame ---
df_result = df.iloc[WINDOW_SIZE - 1:].copy()
df_result["reconstruction_error"] = mse_list
df_result["anomaly"] = anomalies

df_result.to_csv("anomaly_results.csv", index=False)
print(f"Anomali sonuçları kaydedildi  →  toplam anomali: {anomalies.sum()}")

# --- görselleştirme ---
plt.figure(figsize=(14, 4))
plt.plot(df_result["timestamp"], df_result["value"], label="Veri", alpha=0.8)
plt.scatter(
    df_result[df_result["anomaly"]]["timestamp"],
    df_result[df_result["anomaly"]]["value"],
    color="red", label="Anomali", s=20, zorder=5
)
plt.title("Zaman Serisi ve Tespit Edilen Anomaliler")
plt.xlabel("Zaman")
plt.ylabel("Değer")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()