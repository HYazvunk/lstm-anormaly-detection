# ============================================================
# 2) Veri Ön-İşleme  (Normalizasyon + Sliding Window)
# ============================================================

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

WINDOW_SIZE = 10  # pencere uzunluğu

# --- veri yükleme ---
df = pd.read_csv("synthetic_series.csv")
values = df["value"].values.reshape(-1, 1)

# --- normalizasyon (0-1 arası) ---
scaler = MinMaxScaler()
values_scaled = scaler.fit_transform(values)
joblib.dump(scaler, "scaler.save")  # test aşamasında tekrar kullanmak için kaydet


def create_sliding_windows(data, window_size):
    """
    Zaman serisini kayan pencere ile LSTM girişine çevirir.
    Örn: [1,2,3,4,5], window=3  →  [[1,2,3],[2,3,4],[3,4,5]]
    """
    X = []
    for i in range(len(data) - window_size + 1):
        X.append(data[i : i + window_size])
    return np.array(X)


# --- pencerelenmiş veriyi oluştur ---
X = create_sliding_windows(values_scaled, WINDOW_SIZE)
X = X.reshape((X.shape[0], X.shape[1], 1))  # LSTM giriş formatı: (örnekler, adımlar, öznitelik)

np.save("X_train.npy", X)
print(f"Eğitim verisi kaydedildi  →  shape: {X.shape}")