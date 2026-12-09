"""
correction_lag.py — Benchmark autonome de correction du décalage (lag) multi-horizon
Modèles évalués : SARIMA, LSTM et Chronos-3 (prédiction ponctuelle médiane uniquement)
Stratégies testées :
  0) Série brute (inc100)
  1) Différenciation première (Δ inc100)
  2) Log-différenciation (Δ log(inc100 + 1))
  3) LSTM enrichi : Δ log(inc100 + 1) + encodage calendaire (sin/cos) + perte Huber

Exécution : uv run correction_lag.py
"""

import os
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
from chronos import Chronos3Pipeline
from scipy.signal import correlate, correlation_lags
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
from tensorflow.keras.models import Sequential

# ---------------------------------------------------------------------------
# 1. Configuration globale et chargement des données
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "incidence-sd-grippal.csv"
OUTPUT_PNG = PROJECT_ROOT / "comparaison_corrections_lag.png"

SPLIT_DATE = pd.Timestamp("2025-01-15")  # Cutoff strict anti-fuite de données
HORIZONS = [1, 2, 4]                     # Horizons évalués (semaines)
MAX_H = max(HORIZONS)
LSTM_WINDOW = 12                         # Fenêtre d'entrée LSTM (12 semaines = 1 trimestre)
LSTM_EPOCHS = 200
SEED = 42

print("1. Chargement des données du Réseau Sentinelles...")
ful_data = pd.read_csv(DATA_PATH)
ful_data["date"] = pd.to_datetime(ful_data["date"])
ful_data = ful_data.sort_values("date").reset_index(drop=True)

dates_hist = ful_data["date"]
data_raw = ful_data["inc100"].to_numpy(dtype=float)

cutoff_idx = int((dates_hist <= SPLIT_DATE).sum())
n_eval = len(data_raw) - cutoff_idx - MAX_H + 1

print(f"   Total semaines : {len(ful_data)} ({dates_hist.iloc[0]:%Y-%m-%d} -> {dates_hist.iloc[-1]:%Y-%m-%d})")
print(f"   Cutoff test    : {cutoff_idx} train / {len(ful_data) - cutoff_idx} post-cutoff ({SPLIT_DATE:%Y-%m-%d})")
print(f"   Fenêtres test  : {n_eval} origines glissantes pour h in {HORIZONS}")

# Vérités terrain alignées par horizon h in {1, 2, 4}
acts_by_h = {
    h: np.array([data_raw[cutoff_idx + i + h - 1] for i in range(n_eval)], dtype=float)
    for h in HORIZONS
}

# ---------------------------------------------------------------------------
# 2. Métriques de précision et de décalage temporel (lag)
# ---------------------------------------------------------------------------
def compute_optimal_lag(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    """Décalage (en semaines) maximisant l'intercorrélation croisée (0 = absence de lag)."""
    yt = y_true - np.mean(y_true)
    yp = y_pred - np.mean(y_pred)
    if np.std(yt) < 1e-8 or np.std(yp) < 1e-8:
        return 0
    corr = correlate(yt, yp, mode="full")
    lags = correlation_lags(len(yt), len(yp), mode="full")
    return int(lags[np.argmax(corr)])


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    strategy: str,
    model_name: str,
    h: int,
) -> dict:
    return {
        "Stratégie": strategy,
        "Modèle": model_name,
        "Horizon": f"h={h}",
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 3),
        "Lag intercorr. (sem.)": compute_optimal_lag(y_true, y_pred),
        "Écart pic (sem.)": int(np.argmax(y_pred) - np.argmax(y_true)),
    }


def reconstruct_level(pred_steps: np.ndarray, y_anchor: float, mode: str) -> np.ndarray:
    """Reconstruit la trajectoire d'incidence [t, ..., t+MAX_H-1] depuis y_{t-1}."""
    if mode == "raw":
        return np.maximum(0.0, pred_steps)
    if mode == "diff":
        return np.maximum(0.0, y_anchor + np.cumsum(pred_steps))
    if mode in ("log_diff", "log_diff_cal"):
        log_anchor = float(np.log1p(y_anchor))
        log_traj = np.clip(log_anchor + np.cumsum(pred_steps), -20.0, 10.0)
        return np.maximum(0.0, np.expm1(log_traj))
    raise ValueError(f"Mode inconnu : {mode}")


# ---------------------------------------------------------------------------
# 3. Évaluation glissante SARIMA
# ---------------------------------------------------------------------------
def run_sarima_rolling(raw_series: np.ndarray, mode: str) -> dict[int, np.ndarray]:
    if mode == "raw":
        series = raw_series.copy()
        train_end = cutoff_idx
    elif mode == "diff":
        series = np.diff(raw_series)
        train_end = cutoff_idx - 1
    elif mode == "log_diff":
        series = np.diff(np.log1p(raw_series))
        train_end = cutoff_idx - 1
    else:
        raise ValueError(f"Mode SARIMA non supporté : {mode}")

    fitted = SARIMAX(
        series[:train_end],
        order=(1, 0, 1),
        seasonal_order=(1, 0, 0, 52),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    preds_by_h = {h: np.zeros(n_eval) for h in HORIZONS}
    for i in range(n_eval):
        t = cutoff_idx + i
        y_anchor = float(raw_series[t - 1])
        hist_end = t if mode == "raw" else t - 1

        res_t = fitted.apply(series[:hist_end])
        fc_steps = np.asarray(res_t.forecast(steps=MAX_H), dtype=float)
        rec = reconstruct_level(fc_steps, y_anchor, mode)

        for h in HORIZONS:
            preds_by_h[h][i] = rec[h - 1]
    return preds_by_h


# ---------------------------------------------------------------------------
# 4. Évaluation glissante Chronos-3 (prédiction ponctuelle Q50 uniquement)
# ---------------------------------------------------------------------------
print("\n2. Chargement de Chronos-3 (amazon/chronos-3-small)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
chronos_pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map=device)


def run_chronos_rolling(raw_series: np.ndarray, mode: str) -> dict[int, np.ndarray]:
    if mode == "raw":
        series = raw_series.copy()
    elif mode == "diff":
        series = np.diff(raw_series)
    elif mode == "log_diff":
        series = np.diff(np.log1p(raw_series))
    else:
        raise ValueError(f"Mode Chronos-3 non supporté : {mode}")

    preds_by_h = {h: np.zeros(n_eval) for h in HORIZONS}
    for i in range(n_eval):
        t = cutoff_idx + i
        y_anchor = float(raw_series[t - 1])
        hist_end = t if mode == "raw" else t - 1

        ctx = torch.tensor(series[:hist_end], dtype=torch.float32).reshape(1, 1, -1)
        with torch.no_grad():
            q, _ = chronos_pipe.predict_quantiles(
                ctx,
                prediction_length=MAX_H,
                quantile_levels=[0.5],  # Médiane uniquement (pas d'intervalle de confiance)
            )
        fc_steps = q[0][0, :, 0].cpu().numpy()
        rec = reconstruct_level(fc_steps, y_anchor, mode)

        for h in HORIZONS:
            preds_by_h[h][i] = rec[h - 1]
    return preds_by_h


# ---------------------------------------------------------------------------
# 5. Évaluation glissante LSTM multi-horizon
# ---------------------------------------------------------------------------
def run_lstm_rolling(
    raw_series: np.ndarray,
    dates: pd.Series,
    mode: str,
    seq_length: int = LSTM_WINDOW,
    loss_fn: str = "mse",
) -> dict[int, np.ndarray]:
    tf.keras.backend.clear_session()
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    weeks = pd.DatetimeIndex(dates).isocalendar().week.to_numpy(dtype=float)
    sin_w = np.sin(2.0 * np.pi * weeks / 52.0)
    cos_w = np.cos(2.0 * np.pi * weeks / 52.0)

    if mode == "raw":
        target_series = raw_series.copy()
        cal_feats = np.column_stack([sin_w, cos_w])
        train_end_series = cutoff_idx
    elif mode == "diff":
        target_series = np.diff(raw_series)
        cal_feats = np.column_stack([sin_w[1:], cos_w[1:]])
        train_end_series = cutoff_idx - 1
    elif mode in ("log_diff", "log_diff_cal"):
        target_series = np.diff(np.log1p(raw_series))
        cal_feats = np.column_stack([sin_w[1:], cos_w[1:]])
        train_end_series = cutoff_idx - 1
    else:
        raise ValueError(f"Mode LSTM non supporté : {mode}")

    # Normalisation ajustée strictement avant le cutoff
    mu = float(target_series[:train_end_series].mean())
    sigma = float(target_series[:train_end_series].std())
    target_norm = (target_series - mu) / sigma

    if mode == "log_diff_cal":
        features = np.column_stack([target_norm, cal_feats])
    else:
        features = target_norm.reshape(-1, 1)

    n_features = features.shape[1]

    X_all, y_all = [], []
    for idx in range(len(target_norm) - seq_length - MAX_H + 1):
        X_all.append(features[idx : idx + seq_length])
        y_all.append(target_norm[idx + seq_length : idx + seq_length + MAX_H])
    X_all = np.asarray(X_all, dtype=np.float32)
    y_all = np.asarray(y_all, dtype=np.float32)

    test_start = train_end_series - seq_length
    train_end_win = test_start - MAX_H + 1

    X_train, y_train = X_all[:train_end_win], y_all[:train_end_win]
    X_test = X_all[test_start:]

    model = Sequential([
        Input(shape=(seq_length, n_features)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(MAX_H),
    ])
    model.compile(optimizer="adam", loss=loss_fn)
    es = EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)
    model.fit(
        X_train,
        y_train,
        epochs=LSTM_EPOCHS,
        batch_size=32,
        validation_split=0.2,
        callbacks=[es],
        verbose=0,
    )

    pred_scale = model.predict(X_test, verbose=0) * sigma + mu  # (n_eval, MAX_H)

    preds_by_h = {h: np.zeros(n_eval) for h in HORIZONS}
    for i in range(n_eval):
        t = cutoff_idx + i
        y_anchor = float(raw_series[t - 1])
        rec = reconstruct_level(pred_scale[i], y_anchor, mode)
        for h in HORIZONS:
            preds_by_h[h][i] = rec[h - 1]
    return preds_by_h


# ---------------------------------------------------------------------------
# 6. Exécution des expériences et collecte des métriques
# ---------------------------------------------------------------------------
print("\n3. Exécution des stratégies de correction (SARIMA, LSTM, Chronos-3)...")

strategies = [
    ("0. Brut (inc100)", "raw", "mse"),
    ("1. Différence (Δ inc100)", "diff", "mse"),
    ("2. Log-Diff (Δ log(inc100+1))", "log_diff", "mse"),
]

all_rows = []
stored_preds = {}  # (strategy_label, model_name) -> dict[h, np.ndarray]

for strat_label, mode, loss_fn in strategies:
    print(f"   -> {strat_label}...")
    p_sarima = run_sarima_rolling(data_raw, mode=mode)
    p_lstm = run_lstm_rolling(data_raw, dates_hist, mode=mode, loss_fn=loss_fn)
    p_chronos = run_chronos_rolling(data_raw, mode=mode)

    stored_preds[(strat_label, "SARIMA")] = p_sarima
    stored_preds[(strat_label, "LSTM")] = p_lstm
    stored_preds[(strat_label, "Chronos-3")] = p_chronos

    for h in HORIZONS:
        yt = acts_by_h[h]
        all_rows.append(evaluate_predictions(yt, p_sarima[h], strat_label, "SARIMA", h))
        all_rows.append(evaluate_predictions(yt, p_lstm[h], strat_label, "LSTM", h))
        all_rows.append(evaluate_predictions(yt, p_chronos[h], strat_label, "Chronos-3", h))

# Stratégie 3 : correction calendaire + perte Huber dédiée au LSTM
strat_cal = "3. Log-Diff + Calendrier + Huber"
print(f"   -> {strat_cal} (LSTM)...")
p_lstm_cal = run_lstm_rolling(data_raw, dates_hist, mode="log_diff_cal", loss_fn="huber")
stored_preds[(strat_cal, "LSTM")] = p_lstm_cal
for h in HORIZONS:
    all_rows.append(evaluate_predictions(acts_by_h[h], p_lstm_cal[h], strat_cal, "LSTM", h))

df_results = pd.DataFrame(all_rows)

print("\n==========================================================================================")
print("TABLEAU COMPLET DES PERFORMANCES ET DU DÉCALAGE TEMPOREL (POST-CUTOFF 15/01/2025)")
print("==========================================================================================")
print(df_results.to_string(index=False))

print("\n==========================================================================================")
print("ZOOM SUR L'HORIZON h = 4 SEMAINES (OÙ LE DÉCALAGE EST LE PLUS MARQUÉ)")
print("==========================================================================================")
df_h4 = df_results[df_results["Horizon"] == "h=4"].sort_values(["Modèle", "Stratégie"])
print(df_h4.to_string(index=False))

# ---------------------------------------------------------------------------
# 7. Visualisation comparative à horizon h = 4 semaines
# ---------------------------------------------------------------------------
dates_h4 = dates_hist.iloc[cutoff_idx + 3 : cutoff_idx + 3 + n_eval]
yt_h4 = acts_by_h[4]

fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True)

# Panneau 1 : SARIMA
ax = axes[0]
ax.plot(dates_h4, yt_h4, color="#111111", linewidth=2.0, label="Observé (Sentinelles)")
ax.plot(dates_h4, stored_preds[("0. Brut (inc100)", "SARIMA")][4], color="#7f7f7f", linestyle=":", linewidth=1.5, label="SARIMA Brut")
ax.plot(dates_h4, stored_preds[("1. Différence (Δ inc100)", "SARIMA")][4], color="#1f77b4", linestyle="--", linewidth=1.6, label="SARIMA Diff (Δy)")
ax.plot(dates_h4, stored_preds[("2. Log-Diff (Δ log(inc100+1))", "SARIMA")][4], color="#2ca02c", linewidth=1.8, label="SARIMA Log-Diff (Δlog)")
ax.set_title("SARIMA à horizon h = 4 semaines — Effet de la différenciation et du log")
ax.set_ylabel("Incidence / 100k hab.")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)

# Panneau 2 : LSTM
ax = axes[1]
ax.plot(dates_h4, yt_h4, color="#111111", linewidth=2.0, label="Observé (Sentinelles)")
ax.plot(dates_h4, stored_preds[("0. Brut (inc100)", "LSTM")][4], color="#7f7f7f", linestyle=":", linewidth=1.5, label="LSTM Brut")
ax.plot(dates_h4, stored_preds[("1. Différence (Δ inc100)", "LSTM")][4], color="#ff7f0e", linestyle="--", linewidth=1.5, label="LSTM Diff (Δy)")
ax.plot(dates_h4, stored_preds[("2. Log-Diff (Δ log(inc100+1))", "LSTM")][4], color="#1f77b4", linestyle="-.", linewidth=1.5, label="LSTM Log-Diff (Δlog)")
ax.plot(dates_h4, stored_preds[(strat_cal, "LSTM")][4], color="#d62728", linewidth=1.9, label="LSTM Log-Diff + Calendrier + Huber")
ax.set_title("LSTM (L=12) à horizon h = 4 semaines — Effet cumulé log-diff, calendrier et Huber")
ax.set_ylabel("Incidence / 100k hab.")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)

# Panneau 3 : Chronos-3 (prédiction ponctuelle Q50 sans IC)
ax = axes[2]
ax.plot(dates_h4, yt_h4, color="#111111", linewidth=2.0, label="Observé (Sentinelles)")
ax.plot(dates_h4, stored_preds[("0. Brut (inc100)", "Chronos-3")][4], color="#7f7f7f", linestyle=":", linewidth=1.5, label="Chronos-3 Brut (Q50)")
ax.plot(dates_h4, stored_preds[("1. Différence (Δ inc100)", "Chronos-3")][4], color="#1f77b4", linestyle="--", linewidth=1.6, label="Chronos-3 Diff (Δy, Q50)")
ax.plot(dates_h4, stored_preds[("2. Log-Diff (Δ log(inc100+1))", "Chronos-3")][4], color="#9467bd", linewidth=1.8, label="Chronos-3 Log-Diff (Δlog, Q50)")
ax.set_title("Chronos-3 à horizon h = 4 semaines — Effet du contexte différencié et logarithmique")
ax.set_ylabel("Incidence / 100k hab.")
ax.set_xlabel("Date")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nGraphique sauvegardé : {OUTPUT_PNG}")
plt.show()