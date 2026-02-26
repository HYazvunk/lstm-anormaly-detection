# ============================================================
# 3) LSTM Autoencoder  –  Model Tanımlama ve Eğitim
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.callbacks import EarlyStopping

# --- eğitim verisini yükle ---
X_train = np.load("X_train.npy")
print(f"Eğitim verisi yüklendi  →  {X_train.shape}")

timesteps = X_train.shape[1]   # pencere uzunluğu
input_dim  = X_train.shape[2]  # öznitelik sayısı

# --- LSTM Autoencoder mimarisi ---
inputs  = Input(shape=(timesteps, input_dim))
encoded = LSTM(64, activation="relu", return_sequences=False)(inputs)   # encoder
latent  = RepeatVector(timesteps)(encoded)                               # zaman adımlarına yay
decoded = LSTM(64, activation="relu", return_sequences=True)(latent)    # decoder
outputs = TimeDistributed(Dense(1))(decoded)

autoencoder = Model(inputs, outputs)
autoencoder.compile(optimizer="adam", loss="mse")
autoencoder.summary()

# --- erken durdurma ---
early_stop = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)

# --- eğitim ---
history = autoencoder.fit(
    X_train, X_train,       # giriş = çıkış (autoencoder mantığı)
    epochs=50,
    batch_size=32,
    shuffle=True,
    callbacks=[early_stop]
)

# --- eğitim kaybı grafiği ---
plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Eğitim Kaybı")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Eğitim Süreci")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- modeli kaydet ---
autoencoder.save("lstm_autoencoder.h5")
print("Model kaydedildi  →  lstm_autoencoder.h5")