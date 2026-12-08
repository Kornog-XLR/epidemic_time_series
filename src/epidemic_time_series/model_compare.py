"""Comparaison des modèles LSTM (Dataset complet), LSTM (Post-2022) et Chronos-3
aux horizons de 1, 2, 4 et 8 semaines, avec évaluation stricte après le 2025-01-15.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
from chronos import Chronos3Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

# ==============================================================================
# 1. PARAMÈTRES GLOBAUX
# ==============================================================================
DATA_PATH = "data/incidence-sd-grippal.csv"
HORIZONS = [1, 2, 4, 8]
MAX_HORIZON = max(HORIZONS)          # 8 semaines
SEQ_LENGTH = 4                       # Comme dans lstm.py (extrapolation locale robuste)
CONTEXT_LENGTH = 512                 # ~10 ans de contexte passé arrêté à t-1 pour Chronos
CUTOFF_DATE = pd.Timestamp("2025-01-15")     # Date de fin d'entrainement de Chronos-3
POST_COVID_DATE = pd.Timestamp("2022-01-01") # Début du régime post-COVID
EPOCHS = 300
BATCH_SIZE = 32

torch.manual_seed(1)
np.random.seed(1)
tf.random.set_seed(1)

# ==============================================================================
# 2. CHARGEMENT ET REPÉRAGE DES DATES PIVOTS
# ==============================================================================
df = pd.read_csv(DATA_PATH, index_col=[0]).dropna().reset_index(drop=True)
dates = pd.to_datetime(df["date"])
data = df["inc100"].to_numpy(dtype=np.float32)
N = len(data)

# Premier indice strictement postérieur au 2025-01-15 (début de l'évaluation)
split_idx = int(np.searchsorted(dates, CUTOFF_DATE, side="right"))
# Premier indice à partir du 1er janvier 2022
idx_2022 = int(np.searchsorted(dates, POST_COVID_DATE, side="left"))

# Origines de prévision communes : à chaque origine t, la dernière semaine connue est t-1
test_origins = list(range(split_idx, N - MAX_HORIZON + 1))
y_test = np.stack([data[t : t + MAX_HORIZON] for t in test_origins])  # (N_test, MAX_HORIZON)

print(f"Dataset total : {N} semaines ({dates.iloc[0].date()} -> {dates.iloc[-1].date()})")
print(f"Début Post-COVID : {dates.iloc[idx_2022].date()} (index {idx_2022})")
print(f"Début Test (post-Chronos cutoff) : {dates.iloc[split_idx].date()} ({len(test_origins)} origines)")

# ==============================================================================
# 3. FONCTIONS UTILITAIRES POUR LES MODÈLES LSTM
# ==============================================================================
def build_lstm_model(input_shape, forecast_horizon: int):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(forecast_horizon),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_and_predict_lstm(
    series: np.ndarray,
    train_start_idx: int,
    train_end_idx: int,
    origins: list[int],
    seq_length: int,
    max_horizon: int,
    val_ratio: float = 0.2,
    label: str = "LSTM",
):
    """Entraîne un LSTM sur [train_start_idx : train_end_idx], calibre son IC 80%
    sur la validation, et prédit sur `origins` ainsi que le futur immédiat.
    """
    # Normalisation ajustée STRICTEMENT sur la fenêtre d'entraînement autorisée
    train_slice = series[train_start_idx:train_end_idx]
    mean = float(train_slice.mean())
    std = float(train_slice.std())
    series_norm = (series - mean) / std

    # Construction des séquences d'entraînement/validation (cible < train_end_idx)
    X_all, y_all = [], []
    for t in range(train_start_idx, train_end_idx - seq_length - max_horizon + 1):
        X_all.append(series_norm[t : t + seq_length])
        y_all.append(series_norm[t + seq_length : t + seq_length + max_horizon])

    X_all = np.array(X_all).reshape(-1, seq_length, 1)
    y_all = np.array(y_all)

    val_split = int(len(X_all) * (1 - val_ratio))
    X_train, y_train = X_all[:val_split], y_all[:val_split]
    X_val, y_val = X_all[val_split:], y_all[val_split:]

    print(f"Entraînement {label} : {len(X_train)} séq. train, {len(X_val)} séq. val...")
    model = build_lstm_model((seq_length, 1), max_horizon)
    early_stopping = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=min(BATCH_SIZE, max(8, len(X_train) // 4)),
        callbacks=[early_stopping],
        verbose=0,
    )

    # Calibration de l'intervalle 80% [10%, 90%] via les résidus de validation
    yhat_val = model.predict(X_val, verbose=0) * std + mean
    y_val_orig = y_val * std + mean
    val_residuals = y_val_orig - yhat_val
    q10 = np.quantile(val_residuals, 0.10, axis=0)
    q90 = np.quantile(val_residuals, 0.90, axis=0)

    # Prédictions backtest sur les origines communes
    X_test = np.stack([series_norm[t - seq_length : t] for t in origins]).reshape(-1, seq_length, 1)
    test_med = model.predict(X_test, verbose=0) * std + mean
    test_low = np.maximum(0.0, test_med + q10)
    test_high = test_med + q90

    # Prédiction future au-delà de la dernière observation disponible
    last_seq = series_norm[-seq_length:].reshape(1, seq_length, 1)
    fut_med = model.predict(last_seq, verbose=0)[0] * std + mean
    fut_low = np.maximum(0.0, fut_med + q10)
    fut_high = fut_med + q90

    return {
        "test_med": test_med,
        "test_low": test_low,
        "test_high": test_high,
        "fut_med": fut_med,
        "fut_low": fut_low,
        "fut_high": fut_high,
    }


# ==============================================================================
# 4. ENTRAÎNEMENT DES DEUX VARIANTES LSTM
# ==============================================================================
res_lstm_full = train_and_predict_lstm(
    data, train_start_idx=0, train_end_idx=split_idx,
    origins=test_origins, seq_length=SEQ_LENGTH, max_horizon=MAX_HORIZON,
    label="LSTM (Dataset complet)"
)

res_lstm_2022 = train_and_predict_lstm(
    data, train_start_idx=idx_2022, train_end_idx=split_idx,
    origins=test_origins, seq_length=SEQ_LENGTH, max_horizon=MAX_HORIZON,
    label="LSTM (Post-2022)"
)

# ==============================================================================
# 5. ÉVALUATION GLISSANTE DE CHRONOS-3 (CONTEXTE ARRÊTÉ À t-1)
# ==============================================================================
print("Chargement et évaluation glissante de Chronos-3...")
pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")

# Pour chaque origine t >= split_idx, on donne l'historique connu jusqu'à t-1
contexts = np.stack([data[max(0, t - CONTEXT_LENGTH) : t] for t in test_origins])
context_tensor = torch.tensor(contexts, dtype=torch.float32).unsqueeze(1)

c_low_list, c_med_list, c_high_list = [], [], []
for start in range(0, len(context_tensor), BATCH_SIZE):
    batch_ctx = context_tensor[start : start + BATCH_SIZE]
    quantiles, _ = pipe.predict_quantiles(
        batch_ctx,
        prediction_length=MAX_HORIZON,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    q_batch = torch.stack([q[0] for q in quantiles]).numpy()
    c_low_list.append(q_batch[:, :, 0])
    c_med_list.append(q_batch[:, :, 1])
    c_high_list.append(q_batch[:, :, 2])

# Prédiction future Chronos-3 à partir de la fin du dataset
last_ctx = torch.tensor(data[-CONTEXT_LENGTH:], dtype=torch.float32).reshape(1, 1, -1)
q_fut_list, _ = pipe.predict_quantiles(
    last_ctx, prediction_length=MAX_HORIZON, quantile_levels=[0.1, 0.5, 0.9]
)
q_fut = q_fut_list[0][0].numpy()

res_chronos = {
    "test_low": np.maximum(0.0, np.concatenate(c_low_list, axis=0)),
    "test_med": np.concatenate(c_med_list, axis=0),
    "test_high": np.concatenate(c_high_list, axis=0),
    "fut_low": np.maximum(0.0, q_fut[:, 0]),
    "fut_med": q_fut[:, 1],
    "fut_high": q_fut[:, 2],
}

# ==============================================================================
# 6. TABLEAU COMPARATIF DES MÉTRIQUES (APRÈS LE 2025-01-15)
# ==============================================================================
models_results = [
    ("LSTM (Complet)", res_lstm_full, "#d62728", "--"),
    ("LSTM (Post-2022)", res_lstm_2022, "#2ca02c", "-."),
    ("Chronos-3", res_chronos, "#1f77b4", "-"),
]

rows = []
for h in HORIZONS:
    h_idx = h - 1
    y_true_h = y_test[:, h_idx]

    for name, res, _, _ in models_results:
        med = res["test_med"][:, h_idx]
        low = res["test_low"][:, h_idx]
        high = res["test_high"][:, h_idx]

        rmse = np.sqrt(mean_squared_error(y_true_h, med))
        mae = mean_absolute_error(y_true_h, med)
        r2 = r2_score(y_true_h, med)
        cov80 = np.mean((y_true_h >= low) & (y_true_h <= high)) * 100

        rows.append({
            "Horizon (sem.)": h,
            "Modèle": name,
            "RMSE": round(float(rmse), 2),
            "MAE": round(float(mae), 2),
            "R²": round(float(r2), 3),
            "Couverture IC 80% (%)": round(float(cov80), 1),
        })

results_df = pd.DataFrame(rows)
print(f"\n=== COMPARAISON SUR LA PÉRIODE POST-{CUTOFF_DATE.strftime('%Y-%m-%d')} ===")
print(results_df.to_string(index=False))

# ==============================================================================
# 7. GRAPHIQUE 1 : BACKTEST AUX HORIZONS 1, 2, 4 ET 8 SEMAINES
# ==============================================================================
fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(14, 3.6 * len(HORIZONS)), sharex=True)

for ax, h in zip(axes, HORIZONS):
    h_idx = h - 1
    target_dates = [dates.iloc[t + h_idx] for t in test_origins]
    y_true_h = y_test[:, h_idx]

    ax.plot(target_dates, y_true_h, color="black", linewidth=1.8, label="Observé (Réel)")

    for name, res, color, ls in models_results:
        rmse_val = results_df.loc[
            (results_df["Horizon (sem.)"] == h) & (results_df["Modèle"] == name), "RMSE"
        ].values[0]
        ax.plot(
            target_dates,
            res["test_med"][:, h_idx],
            color=color,
            linestyle=ls,
            linewidth=1.5,
            label=f"{name} (RMSE={rmse_val})",
        )
        ax.fill_between(
            target_dates,
            res["test_low"][:, h_idx],
            res["test_high"][:, h_idx],
            color=color,
            alpha=0.10,
        )

    ax.set_title(f"Horizon h = {h} semaine(s) — Prédictions vs Réalité (après le {CUTOFF_DATE.strftime('%Y-%m-%d')})")
    ax.set_ylabel("Incidence / 100k hab.")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=9)

plt.tight_layout()
plt.show()

# ==============================================================================
# 8. GRAPHIQUE 2 : PRÉDICTION FUTURE À 1, 2, 4 ET 8 SEMAINES
# ==============================================================================
last_date = dates.iloc[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=MAX_HORIZON, freq="W-MON")

zoom_weeks = 26
fig, ax = plt.subplots(figsize=(13, 5.5))
ax.plot(
    dates.iloc[-zoom_weeks:],
    data[-zoom_weeks:],
    color="black",
    marker="o",
    markersize=3,
    label="Historique récent",
)
ax.axvline(last_date, color="gray", linestyle=":", linewidth=1.2, label="Dernière observation")

for name, res, color, ls in models_results:
    ax.plot(
        future_dates,
        res["fut_med"],
        color=color,
        linestyle=ls,
        marker="o",
        markersize=4,
        label=f"Prédiction {name}",
    )
    ax.fill_between(
        future_dates,
        res["fut_low"],
        res["fut_high"],
        color=color,
        alpha=0.14,
    )

ax.set_title(f"Prévision future à 1, 2, 4 et 8 semaines (à partir du {last_date.strftime('%Y-%m-%d')})")
ax.set_xlabel("Date")
ax.set_ylabel("Incidence pour 100 000 hab.")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()