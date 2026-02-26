# ============================================================
# 1) Sentetik Zaman Serisi Üretimi ve Görselleştirme
# ============================================================
# Sinüs tabanlı sentetik veri üretilir, 3 farklı bölgeye
# kontrollü anomali eklenir ve CSV olarak kaydedilir.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)  # tekrarlanabilirlik için sabit tohum

# --- 1000 saatlik zaman serisi oluştur ---
t = np.arange(0, 1000)
data = np.sin(0.02 * t) + 0.1 * np.random.normal(size=len(t))

# --- belirli aralıklara anomali ekle ---
data[200:210] += 2      # pozitif sıçrama
data[500:510] -= 3      # negatif çökme
data[800:805] += 1.5    # küçük ani sıçrama

# --- DataFrame oluştur ---
df = pd.DataFrame({
    "timestamp": pd.date_range(start="2026-01-01", periods=len(t), freq="H"),
    "value": data
})
print(df.head())

df.to_csv("synthetic_series.csv", index=False)
print("Veri 'synthetic_series.csv' olarak kaydedildi.")

# --- grafik ---
plt.figure(figsize=(14, 4))
plt.plot(df["timestamp"], df["value"], label="Veri")
plt.title("Sentetik Zaman Serisi (3 adet anomali içeriyor)")
plt.xlabel("Zaman")
plt.ylabel("Değer")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()