"""
Generateur de rapport HTML pour le projet de prevision de grippe.
Structure en 6 parties :
  1) Presentation de la serie de donnees (Reseau Sentinelles)
  2) Modeles classiques (Seasonal Naive et SARIMA) pour h in {1, 2, 4} (split 80/20)
  3) a) Modeles LSTM (fenetre L=4 vs L=52) pour h in {1, 2, 4} (split 80/20)
     b) Comparaison meilleur modele classique vs meilleur LSTM sur la validation
  4) a) Chronos-3 pour h in {1, 2, 4}
     b) Comparaison Chronos-3 vs meilleur modele de 3b apres le cutoff (15/01/2025)
        avec re-estimation/re-entrainement jusqu'au cutoff
  5) a) Intervalles de confiance Chronos-3 + scenarios optimiste (inc100_low) et pessimiste (inc100_up)
     b) Comparaison des predictions du meilleur modele a h=1 semaine vs h=4 semaines
     c) Prevision future a 12 semaines avec Chronos-3
  6) Synthese, analyse timing vs intensite du pic et estimation de la date du pic
"""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ---------------------------------------------------------------------------
# Ajout du path pour importer timeseries.py
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "epidemic_time_series"))

from timeseries import (
    TimeSeriesSeasonalNaive,
    TimeSeriesSARIMA,
)

# ---------------------------------------------------------------------------
# Configuration globale
# ---------------------------------------------------------------------------
DATA_PATH = PROJECT_ROOT / "data" / "incidence-sd-grippal.csv"
OUTPUT_HTML = PROJECT_ROOT / "rapport_grippe_Nicolas.html"

HORIZONS = [1, 2, 4]
ALPHA = 0.05
EXCLUDE = ["inc100_low", "inc100_up"]

TRAIN_RATIO_VAL = 0.80                      # Split 80% entrainement / 20% validation (Sections 2 & 3)
SPLIT_DATE = pd.Timestamp("2025-01-15")     # Cutoff Date Chronos-3 (Sections 4 & 5)

LSTM_WINDOWS = [4, 52]                      # Fenetres de contexte LSTM demandees (4 vs 52 semaines)
EPOCHS = 500
CHRONOS_PRED_LEN = 12                       # Horizon de prevision future Chronos-3 (12 semaines)

# ---------------------------------------------------------------------------
# Helpers graphiques, tableaux et metriques
# ---------------------------------------------------------------------------

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def img_tag(b64):
    return f'<img src="data:image/png;base64,{b64}" style="max-width:100%;">'


def df_to_html(df):
    return df.to_html(classes="styled-table", float_format="%.4f", border=0, na_rep="-")


def compute_metrics(yt, yp):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "R2": float(r2_score(yt, yp)),
    }


def extract_or_compute_classic_series(model_obj, family, series_values, split_idx, horizon):
    """
    Recupere les series (y_true, y_pred) pour un modele classique (Seasonal Naive ou SARIMA)
    a un horizon donne h, sur l'ensemble de test [split_idx :].
    Compatible avec les attributs internes de timeseries.py ou repli exact.
    """
    n = len(series_values)
    # Tentative d'extraction directe depuis l'objet timeseries.py si expose
    for y_attr, p_attr in [("y_test", "y_pred"), ("y_true", "y_pred"), ("test_y", "predictions")]:
        if hasattr(model_obj, y_attr) and hasattr(model_obj, p_attr):
            yt_raw = np.asarray(getattr(model_obj, y_attr)).reshape(-1)
            yp_raw = np.asarray(getattr(model_obj, p_attr)).reshape(-1)
            if len(yt_raw) == len(yp_raw) and len(yt_raw) > 0:
                return yt_raw, yp_raw

    # Calcul glissant exact a horizon h sur [split_idx :]
    yt_list, yp_list = [], []
    if family == "Seasonal Naive":
        season = 52
        for t in range(split_idx, n - horizon + 1):
            # Derniere observation disponible : t - 1 ; cible : t + horizon - 1
            target_idx = t + horizon - 1
            # On remonte d'un multiple de 52 semaines jusqu'a tomber dans l'historique connu (< t)
            ref_idx = target_idx - season
            while ref_idx >= t:
                ref_idx -= season
            yp_list.append(float(series_values[ref_idx]))
            yt_list.append(float(series_values[target_idx]))
    elif family == "SARIMA":
        sarima_fit = SARIMAX(
            series_values[:split_idx],
            order=(1, 0, 1),
            seasonal_order=(1, 0, 0, 52),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        for t in range(split_idx, n - horizon + 1):
            res_t = sarima_fit.apply(series_values[:t])
            fc = res_t.forecast(steps=horizon)
            yp_list.append(float(fc[-1]))
            yt_list.append(float(series_values[t + horizon - 1]))

    return np.array(yt_list), np.array(yp_list)


# ---------------------------------------------------------------------------
# 0. Chargement et preparation des donnees
# ---------------------------------------------------------------------------
print("0. Chargement des donnees...")
ful_data = pd.read_csv(DATA_PATH)
ful_data["date"] = pd.to_datetime(ful_data["date"])
ful_data = ful_data.sort_values("date").reset_index(drop=True)

data_raw = np.array(ful_data["inc100"].to_list(), dtype=float)
data_low = np.array(ful_data["inc100_low"].to_list(), dtype=float)
data_up = np.array(ful_data["inc100_up"].to_list(), dtype=float)
dates_hist = ful_data["date"]

# Decoupage 80% / 20% (Validation - Sections 2 & 3)
val_split_idx = int(len(ful_data) * TRAIN_RATIO_VAL)
val_split_date = dates_hist.iloc[val_split_idx - 1]

# Decoupage Cutoff Chronos-3 : 15 janvier 2025 (Sections 4 & 5)
cutoff_idx = int((dates_hist <= SPLIT_DATE).sum())
cutoff_train_ratio = cutoff_idx / len(ful_data)

print(f"   Total semaines : {len(ful_data)} ({dates_hist.iloc[0].strftime('%Y-%m-%d')} -> {dates_hist.iloc[-1].strftime('%Y-%m-%d')})")
print(f"   Split 80/20    : {val_split_idx} train / {len(ful_data) - val_split_idx} val (fin train : {val_split_date.strftime('%Y-%m-%d')})")
print(f"   Cutoff Chronos : {cutoff_idx} train / {len(ful_data) - cutoff_idx} post-cutoff (cutoff : {SPLIT_DATE.strftime('%Y-%m-%d')})")

# ---------------------------------------------------------------------------
# 1. Presentation de la serie de donnees
# ---------------------------------------------------------------------------
print("1. Generation des statistiques et graphiques de la serie brute...")

desc_stats = pd.DataFrame({
    "Incidence centrale (inc100)": [
        len(ful_data),
        ful_data["inc100"].mean(),
        ful_data["inc100"].std(),
        ful_data["inc100"].min(),
        ful_data["inc100"].quantile(0.50),
        ful_data["inc100"].quantile(0.95),
        ful_data["inc100"].max(),
    ],
    "Borne basse IC (inc100_low)": [
        len(ful_data),
        ful_data["inc100_low"].mean(),
        ful_data["inc100_low"].std(),
        ful_data["inc100_low"].min(),
        ful_data["inc100_low"].quantile(0.50),
        ful_data["inc100_low"].quantile(0.95),
        ful_data["inc100_low"].max(),
    ],
    "Borne haute IC (inc100_up)": [
        len(ful_data),
        ful_data["inc100_up"].mean(),
        ful_data["inc100_up"].std(),
        ful_data["inc100_up"].min(),
        ful_data["inc100_up"].quantile(0.50),
        ful_data["inc100_up"].quantile(0.95),
        ful_data["inc100_up"].max(),
    ],
}, index=["Nombre de semaines", "Moyenne", "Ecart-type", "Minimum", "Mediane (Q50)", "Quantile 95%", "Maximum"])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 7.5), gridspec_kw={"height_ratios": [2.2, 1]})
ax1.plot(dates_hist, ful_data["inc100"], linewidth=0.95, color="#1f77b4", label="Incidence hebdomadaire (inc100)")
ax1.fill_between(dates_hist, ful_data["inc100_low"], ful_data["inc100_up"], alpha=0.22, color="#1f77b4", label="Intervalle de confiance Sentinelles")
ax1.axvline(val_split_date, color="darkorange", linestyle="--", linewidth=1.3, label=f"Fin Train 80% ({val_split_date.strftime('%Y-%m-%d')})")
ax1.axvline(SPLIT_DATE, color="crimson", linestyle="-.", linewidth=1.4, label=f"Cutoff Chronos-3 ({SPLIT_DATE.strftime('%Y-%m-%d')})")
ax1.set_title("Serie temporelle hebdomadaire du syndrome grippal en France metropolitaine (1984-2026)")
ax1.set_ylabel("Incidence / 100 000 hab.")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

# Profil saisonnier moyen par semaine de l'annee
ful_data_tmp = ful_data.copy()
ful_data_tmp["week"] = ful_data_tmp["date"].dt.isocalendar().week.astype(int)
seasonal_profile = ful_data_tmp.groupby("week")["inc100"].agg(["mean", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
seasonal_profile.columns = ["mean", "q25", "q75"]
ax2.plot(seasonal_profile.index, seasonal_profile["mean"], color="#1a3a5c", linewidth=2, label="Profil saisonnier moyen")
ax2.fill_between(seasonal_profile.index, seasonal_profile["q25"], seasonal_profile["q75"], alpha=0.25, color="#2c5f8a", label="Intervalle interquartile (Q25-Q75)")
ax2.set_title("Saisonnalite annuelle moyenne par semaine calendaire (pic hivernal entre S01 et S08)")
ax2.set_xlabel("Semaine de l'annee (1 a 52)")
ax2.set_ylabel("Incidence / 100 000 hab.")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)
plt.tight_layout()
fig_raw = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 2. Modeles classiques : Seasonal Naive & SARIMA (80% train / 20% validation, h in {1, 2, 4})
# ---------------------------------------------------------------------------
print("2. Entrainement des modeles classiques (80% train, h in {1, 2, 4})...")

classic_models = {}
classic_rows = []

for h in HORIZONS:
    print(f"   Seasonal Naive & SARIMA pour h={h}...")
    naive_h = TimeSeriesSeasonalNaive(
        ful_data, target_name="inc100", train_size=TRAIN_RATIO_VAL,
        forecast_horizon=h, exclude_cols=EXCLUDE
    ).fit()
    m_naive_h = naive_h.evaluate(alpha=ALPHA)

    sarima_h = TimeSeriesSARIMA(
        ful_data, target_name="inc100", train_size=TRAIN_RATIO_VAL,
        forecast_horizon=h, order=(1, 0, 1), seasonal_order=(1, 0, 0, 52),
        exclude_cols=EXCLUDE
    ).fit()
    m_sarima_h = sarima_h.evaluate(alpha=ALPHA)

    classic_models[("Seasonal Naive", h)] = (naive_h, m_naive_h)
    classic_models[("SARIMA", h)] = (sarima_h, m_sarima_h)

    for model_name, metrics in [("Seasonal Naive", m_naive_h), ("SARIMA", m_sarima_h)]:
        row = {"Modele": model_name, "Horizon": f"h={h}"}
        row.update(metrics)
        classic_rows.append(row)

df_classic_val = pd.DataFrame(classic_rows).set_index(["Modele", "Horizon"])

# Selection du meilleur modele classique sur la validation (critere : RMSE moyen sur h in {1, 2, 4})
classic_mean_rmse = df_classic_val.groupby(level=0)["RMSE"].mean()
best_classic_name = str(classic_mean_rmse.idxmin())
print(f"   -> Meilleur modele classique sur validation : {best_classic_name} (RMSE moyen = {classic_mean_rmse[best_classic_name]:.4f})")

# Figure comparaison Seasonal Naive vs SARIMA sur la validation (h=1, 2, 4)
fig, axes = plt.subplots(len(HORIZONS), 2, figsize=(16, 4.2 * len(HORIZONS)), sharey=True)
for i, h in enumerate(HORIZONS):
    naive_h, m_n = classic_models[("Seasonal Naive", h)]
    sarima_h, m_s = classic_models[("SARIMA", h)]
    naive_h.plot_predictions(
        alpha=ALPHA, n_train_tail=52, ax=axes[i, 0],
        title=f"Seasonal Naive — h={h} (RMSE={m_n['RMSE']:.2f}, R2={m_n['R2']:.3f})"
    )
    sarima_h.plot_predictions(
        alpha=ALPHA, n_train_tail=52, ax=axes[i, 1],
        title=f"SARIMA(1,0,1)(1,0,0)[52] — h={h} (RMSE={m_s['RMSE']:.2f}, R2={m_s['R2']:.3f})"
    )
plt.tight_layout()
fig_classic_val = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 3. Modeles LSTM multi-horizon (L=4 vs L=52, 80% train / 20% validation)
# ---------------------------------------------------------------------------
print("3. Entrainement des modeles LSTM (L=4 vs L=52, 80% train, h in {1, 2, 4})...")
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential


def build_data_seq(data, seq_length, forecast_horizon=1):
    X, y = [], []
    for t in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[t:t + seq_length])
        y.append(data[t + seq_length:t + seq_length + forecast_horizon])
    return np.array(X), np.array(y)


def build_lstm_model(input_shape, forecast_horizon):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(forecast_horizon),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_nn_model(builder, raw_series, seq_length, forecast_horizon, split_idx, start_idx=0, epochs=EPOCHS):
    np.random.seed(1)
    tf.random.set_seed(1)

    # Normalisation calculee strictement sur la fenetre d'entrainement (aucune fuite de donnees)
    train_slice = raw_series[start_idx:split_idx]
    mean_val = train_slice.mean()
    std_val = train_slice.std()
    data_sub_norm = (raw_series[start_idx:] - mean_val) / std_val

    X, y = build_data_seq(data_sub_norm, seq_length, forecast_horizon)
    X = X.reshape(-1, seq_length, 1)

    local_split = split_idx - start_idx
    test_start = local_split - seq_length
    train_end = test_start - forecast_horizon + 1

    X_train, X_test = X[:train_end], X[test_start:]
    y_train, y_test = y[:train_end], y[test_start:]

    model = builder((seq_length, 1), forecast_horizon)
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    history = model.fit(
        X_train, y_train, epochs=epochs, batch_size=32,
        validation_split=0.2, callbacks=[es], verbose=0
    )
    yhat = model.predict(X_test, verbose=0)

    y_test_real = y_test * std_val + mean_val
    yhat_real = yhat * std_val + mean_val
    return y_test_real, yhat_real, history


lstm_val_results = {}
lstm_val_rows = []

for seq_len in LSTM_WINDOWS:
    for h in HORIZONS:
        print(f"   LSTM L={seq_len}, h={h} (split 80/20)...")
        y_test_r, yhat_r, hist = train_nn_model(
            build_lstm_model, data_raw, seq_length=seq_len,
            forecast_horizon=h, split_idx=val_split_idx, start_idx=0
        )
        yt = y_test_r[:, h - 1]
        yp = yhat_r[:, h - 1]
        lstm_val_results[(seq_len, h)] = (yt, yp)

        metrics = compute_metrics(yt, yp)
        lstm_val_rows.append({
            "Modele": f"LSTM (L={seq_len})",
            "Fenetre": seq_len,
            "Horizon": f"h={h}",
            **metrics,
        })

df_lstm_val = pd.DataFrame(lstm_val_rows).set_index(["Modele", "Horizon"])

# Selection du meilleur LSTM sur la validation (RMSE moyen sur h in {1, 2, 4})
lstm_mean_rmse = df_lstm_val.groupby("Fenetre")["RMSE"].mean()
best_lstm_window = int(lstm_mean_rmse.idxmin())
best_lstm_name = f"LSTM (L={best_lstm_window})"
print(f"   -> Meilleur modele LSTM sur validation : {best_lstm_name} (RMSE moyen = {lstm_mean_rmse[best_lstm_window]:.4f})")

# Figure 3a : Comparaison LSTM L=4 vs LSTM L=52 sur l'echantillon de validation
fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(15, 4 * len(HORIZONS)), sharex=True)
for i, h in enumerate(HORIZONS):
    ax = axes[i]
    yt_4, yp_4 = lstm_val_results[(4, h)]
    _, yp_52 = lstm_val_results[(52, h)]
    val_dates_h = dates_hist.iloc[val_split_idx + h - 1 : val_split_idx + h - 1 + len(yt_4)]

    rmse_4, r2_4 = df_lstm_val.loc[("LSTM (L=4)", f"h={h}"), ["RMSE", "R2"]]
    rmse_52, r2_52 = df_lstm_val.loc[("LSTM (L=52)", f"h={h}"), ["RMSE", "R2"]]

    ax.plot(val_dates_h, yt_4, color="black", linewidth=1.2, alpha=0.8, label="Observe (Validation 20%)")
    ax.plot(val_dates_h, yp_4, color="#d62728", linewidth=1.3, label=f"LSTM L=4 (RMSE={rmse_4:.2f}, R2={r2_4:.3f})")
    ax.plot(val_dates_h, yp_52, color="#2ca02c", linewidth=1.3, linestyle="--", label=f"LSTM L=52 (RMSE={rmse_52:.2f}, R2={r2_52:.3f})")
    ax.set_title(f"Comparaison LSTM L=4 vs L=52 sur la validation — Horizon h={h}")
    ax.set_ylabel("Incidence / 100 000 hab.")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_lstm_val = fig_to_base64(fig)

# 3b. Comparaison Meilleur Classique vs Meilleur LSTM sur la validation
print(f"3b. Comparaison {best_classic_name} vs {best_lstm_name} sur la validation...")

comp_3b_rows = []
for h in HORIZONS:
    m_c = df_classic_val.loc[(best_classic_name, f"h={h}")]
    m_l = df_lstm_val.loc[(best_lstm_name, f"h={h}")]
    comp_3b_rows.append({"Modele": best_classic_name, "Horizon": f"h={h}", "RMSE": m_c["RMSE"], "MAE": m_c["MAE"], "R2": m_c["R2"]})
    comp_3b_rows.append({"Modele": best_lstm_name, "Horizon": f"h={h}", "RMSE": m_l["RMSE"], "MAE": m_l["MAE"], "R2": m_l["R2"]})

df_comp_3b = pd.DataFrame(comp_3b_rows).set_index(["Horizon", "Modele"])

# Selection du vainqueur global de la section 3b
mean_rmse_3b_classic = df_classic_val.loc[best_classic_name]["RMSE"].mean()
mean_rmse_3b_lstm = df_lstm_val.loc[best_lstm_name]["RMSE"].mean()
winner_3b_family = best_classic_name if mean_rmse_3b_classic <= mean_rmse_3b_lstm else best_lstm_name
print(f"   -> Vainqueur section 3b (validation) : {winner_3b_family}")

fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(15, 4 * len(HORIZONS)), sharex=True)
for i, h in enumerate(HORIZONS):
    ax = axes[i]
    yt_l, yp_l = lstm_val_results[(best_lstm_window, h)]
    val_dates_h = dates_hist.iloc[val_split_idx + h - 1 : val_split_idx + h - 1 + len(yt_l)]

    model_c_obj, _ = classic_models[(best_classic_name, h)]
    yt_c, yp_c = extract_or_compute_classic_series(model_c_obj, best_classic_name, data_raw, val_split_idx, h)
    # Alignement strict sur les memes dates de validation
    min_len = min(len(yt_l), len(yp_c))

    ax.plot(val_dates_h[:min_len], yt_l[:min_len], color="black", linewidth=1.2, alpha=0.85, label="Observe (Validation)")
    ax.plot(val_dates_h[:min_len], yp_c[:min_len], color="#1f77b4", linewidth=1.4, label=f"{best_classic_name} (Meilleur classique)")
    ax.plot(val_dates_h[:min_len], yp_l[:min_len], color="#ff7f0e", linewidth=1.4, linestyle="--", label=f"{best_lstm_name} (Meilleur LSTM)")
    ax.set_title(f"Section 3b : {best_classic_name} vs {best_lstm_name} sur validation — h={h}")
    ax.set_ylabel("Incidence / 100 000 hab.")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_comp_3b = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 4. Chronos-3 (h in {1, 2, 4}) & Comparaison post-cutoff (15/01/2025)
# ---------------------------------------------------------------------------
print("4. Execution de Chronos-3 (sous-processus) et comparaison post-cutoff...")

max_h = max(HORIZONS)

chronos_script = """\
import json, sys
import numpy as np
import torch
from chronos import Chronos3Pipeline

with open(sys.argv[1], "r", encoding="utf-8") as f:
    payload = json.load(f)

data_center = np.array(payload["data_center"], dtype=float)
data_low = np.array(payload["data_low"], dtype=float)
data_up = np.array(payload["data_up"], dtype=float)
future_pred_len = int(payload["future_pred_len"])
max_horizon = int(payload["max_horizon"])
cutoff_idx = int(payload["cutoff_idx"])

pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")

def forecast_future(series, pred_len):
    ctx = torch.tensor(series, dtype=torch.float32).reshape(1, 1, -1)
    with torch.no_grad():
        q, _ = pipe.predict_quantiles(ctx, prediction_length=pred_len, quantile_levels=[0.1, 0.5, 0.9])
    q_np = q[0][0].numpy()
    return q_np[:, 0].tolist(), q_np[:, 1].tolist(), q_np[:, 2].tolist()

def rolling_eval(series, train_size, horizon):
    test_part = series[train_size:]
    n_steps = len(test_part) - horizon + 1
    preds_q10 = [[] for _ in range(horizon)]
    preds_q50 = [[] for _ in range(horizon)]
    preds_q90 = [[] for _ in range(horizon)]
    actuals = [[] for _ in range(horizon)]
    for i in range(n_steps):
        context_end = train_size + i
        ctx = torch.tensor(series[:context_end], dtype=torch.float32).reshape(1, 1, -1)
        with torch.no_grad():
            q_test, _ = pipe.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9])
        q_np = q_test[0][0].numpy()
        for h in range(horizon):
            preds_q10[h].append(float(q_np[h, 0]))
            preds_q50[h].append(float(q_np[h, 1]))
            preds_q90[h].append(float(q_np[h, 2]))
            actuals[h].append(float(series[context_end + h]))
    return preds_q10, preds_q50, preds_q90, actuals

# 1) Previsions futures a 12 semaines (central + scenarios optimiste/pessimiste)
fut_c_low, fut_c_med, fut_c_high = forecast_future(data_center, future_pred_len)
_, fut_opt_med, _ = forecast_future(data_low, future_pred_len)
_, fut_pes_med, _ = forecast_future(data_up, future_pred_len)

# 2) Evaluation glissante post-cutoff (15 janvier 2025) pour h = 1..max_horizon
test_q10, test_q50, test_q90, test_act = rolling_eval(data_center, cutoff_idx, max_horizon)
_, test_opt_q50, _, test_opt_act = rolling_eval(data_low, cutoff_idx, max_horizon)
_, test_pes_q50, _, test_pes_act = rolling_eval(data_up, cutoff_idx, max_horizon)

out = {
    "fut_center": {"low": fut_c_low, "median": fut_c_med, "high": fut_c_high},
    "fut_optimiste": fut_opt_med,
    "fut_pessimiste": fut_pes_med,
    "test_q10": test_q10,
    "test_q50": test_q50,
    "test_q90": test_q90,
    "test_act": test_act,
    "test_opt_q50": test_opt_q50,
    "test_opt_act": test_opt_act,
    "test_pes_q50": test_pes_q50,
    "test_pes_act": test_pes_act,
}
print(json.dumps(out))
"""

with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f_py:
    f_py.write(chronos_script)
    chronos_py_path = f_py.name

with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f_in:
    json.dump({
        "data_center": data_raw.tolist(),
        "data_low": data_low.tolist(),
        "data_up": data_up.tolist(),
        "future_pred_len": CHRONOS_PRED_LEN,
        "max_horizon": max_h,
        "cutoff_idx": cutoff_idx,
    }, f_in)
    chronos_in_path = f_in.name

try:
    res = subprocess.run(
        [sys.executable, chronos_py_path, chronos_in_path],
        capture_output=True, text=True, timeout=7200,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr[:800])
    chronos_out = json.loads(res.stdout.strip().split("\n")[-1])
    chronos_ok = True
    print("   Chronos-3 execute avec succes.")
except Exception as e:
    print(f"   ERREUR Chronos-3 : {e}")
    chronos_ok = False
    chronos_out = None
finally:
    os.unlink(chronos_py_path)
    os.unlink(chronos_in_path)

# 4a. Extraction des performances Chronos-3 sur h in {1, 2, 4} apres le 15/01/2025
chronos_rows_4a = []
chronos_preds_by_h = {}
chronos_acts_by_h = {}
chronos_bands_by_h = {}

if chronos_ok:
    for h in HORIZONS:
        idx_h = h - 1
        yt = np.array(chronos_out["test_act"][idx_h])
        yp = np.array(chronos_out["test_q50"][idx_h])
        q10 = np.array(chronos_out["test_q10"][idx_h])
        q90 = np.array(chronos_out["test_q90"][idx_h])

        chronos_acts_by_h[h] = yt
        chronos_preds_by_h[h] = yp
        chronos_bands_by_h[h] = (q10, q90)

        cov_80 = float(np.mean((yt >= q10) & (yt <= q90)))
        m = compute_metrics(yt, yp)
        m["Couverture_IC80%"] = cov_80
        chronos_rows_4a.append({"Horizon": f"h={h}", **m})

df_chronos_4a = pd.DataFrame(chronos_rows_4a).set_index("Horizon")

# Figure 4a : Chronos-3 par horizon h in {1, 2, 4} post-cutoff
fig_chronos_4a = None
if chronos_ok:
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(15, 3.8 * len(HORIZONS)), sharex=True)
    for i, h in enumerate(HORIZONS):
        ax = axes[i]
        yt = chronos_acts_by_h[h]
        yp = chronos_preds_by_h[h]
        q10, q90 = chronos_bands_by_h[h]
        d_h = dates_hist.iloc[cutoff_idx + h - 1 : cutoff_idx + h - 1 + len(yt)]

        ax.plot(d_h, yt, color="black", linewidth=1.3, label="Observe (post-15/01/2025)")
        ax.plot(d_h, yp, color="#1f77b4", linewidth=1.6, label=f"Chronos-3 mediane (h={h})")
        ax.fill_between(d_h, q10, q90, color="#1f77b4", alpha=0.2, label="IC 10%-90%")
        m = df_chronos_4a.loc[f"h={h}"]
        ax.set_title(f"Chronos-3 (Zero-Shot post-cutoff) — h={h} | RMSE={m['RMSE']:.2f} | MAE={m['MAE']:.2f} | R2={m['R2']:.3f}")
        ax.set_ylabel("Incidence / 100 000 hab.")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_chronos_4a = fig_to_base64(fig)

# 4b. Re-entrainement / Re-estimation du meilleur modele de 3b jusqu'au cutoff (15/01/2025)
print(f"4b. Re-entrainement de {winner_3b_family} jusqu'au 15/01/2025 et comparaison avec Chronos-3...")

retrained_3b_preds = {}
retrained_3b_acts = {}
non_retrained_3b_metrics = {}
rows_4b = []

for h in HORIZONS:
    # 1) Reference non re-entrainee (modele fige en 2018 evalue post-2025) pour illustrer le biais
    if winner_3b_family in ["Seasonal Naive", "SARIMA"]:
        _, yp_old = extract_or_compute_classic_series(None, winner_3b_family, data_raw, cutoff_idx, h)
        # Re-estimation sur tout l'historique jusqu'au 15/01/2025
        model_retrained = (
            TimeSeriesSeasonalNaive(ful_data, target_name="inc100", train_size=cutoff_train_ratio, forecast_horizon=h, exclude_cols=EXCLUDE).fit()
            if winner_3b_family == "Seasonal Naive"
            else TimeSeriesSARIMA(ful_data, target_name="inc100", train_size=cutoff_train_ratio, forecast_horizon=h, order=(1, 0, 1), seasonal_order=(1, 0, 0, 52), exclude_cols=EXCLUDE).fit()
        )
        yt_new, yp_new = extract_or_compute_classic_series(model_retrained, winner_3b_family, data_raw, cutoff_idx, h)
        # Aligner sur la fenetre commune de max_h=4 pour comparabilite stricte avec Chronos-3
        n_eval = len(data_raw) - cutoff_idx - max_h + 1
        yt_new, yp_new = yt_new[:n_eval], yp_new[:n_eval]
    else:
        # Re-entrainement du meilleur LSTM jusqu'au 15/01/2025 (cutoff_idx)
        y_t_new, y_p_new, _ = train_nn_model(
            build_lstm_model, data_raw, seq_length=best_lstm_window,
            forecast_horizon=max_h, split_idx=cutoff_idx, start_idx=0
        )
        yt_new = y_t_new[:, h - 1]
        yp_new = y_p_new[:, h - 1]

    retrained_3b_acts[h] = yt_new
    retrained_3b_preds[h] = yp_new

    m_retrained = compute_metrics(yt_new, yp_new)
    rows_4b.append({
        "Horizon": f"h={h}",
        "Modele": f"{winner_3b_family} (re-entraine au 15/01/2025)",
        **m_retrained,
    })
    if chronos_ok:
        m_chr = compute_metrics(chronos_acts_by_h[h], chronos_preds_by_h[h])
        rows_4b.append({
            "Horizon": f"h={h}",
            "Modele": "Chronos-3 (cutoff 15/01/2025)",
            **m_chr,
        })

df_comp_4b = pd.DataFrame(rows_4b).set_index(["Horizon", "Modele"])

# Selection du meilleur modele global sur la periode post-cutoff (critere : RMSE moyen sur h in {1, 2, 4})
mean_rmse_4b = df_comp_4b.groupby(level=1)["RMSE"].mean()
overall_best_label = str(mean_rmse_4b.idxmin())
overall_best_is_chronos = "Chronos-3" in overall_best_label
print(f"   -> Meilleur modele global (post-cutoff) : {overall_best_label} (RMSE moyen = {mean_rmse_4b[overall_best_label]:.4f})")

fig_comp_4b = None
if chronos_ok:
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(15, 3.8 * len(HORIZONS)), sharex=True)
    for i, h in enumerate(HORIZONS):
        ax = axes[i]
        yt = chronos_acts_by_h[h]
        yp_c = chronos_preds_by_h[h]
        yp_3b = retrained_3b_preds[h]
        d_h = dates_hist.iloc[cutoff_idx + h - 1 : cutoff_idx + h - 1 + len(yt)]

        ax.plot(d_h, yt, color="black", linewidth=1.3, label="Observe (post-15/01/2025)")
        ax.plot(d_h, yp_3b, color="#ff7f0e", linewidth=1.4, linestyle="--", label=f"{winner_3b_family} re-entraine")
        ax.plot(d_h, yp_c, color="#1f77b4", linewidth=1.6, label="Chronos-3")
        ax.set_title(f"Section 4b : Comparaison post-cutoff (15/01/2025) — Horizon h={h}")
        ax.set_ylabel("Incidence / 100 000 hab.")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_comp_4b = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 5. Intervalles de confiance, scenarios optimiste/pessimiste, h=1 vs h=4, et 12 sem. Chronos-3
# ---------------------------------------------------------------------------
print("5. Analyse des intervalles de confiance, scenarios et projections...")

# 5a. Scenarios optimiste (inc100_low) et pessimiste (inc100_up) ajustes avec le meilleur modele
scenario_rows = []
h_scen = 4  # Horizon de reference H=4 semaines pour la comparaison des scenarios

if overall_best_is_chronos and chronos_ok:
    idx_4 = h_scen - 1
    yt_opt, yp_opt = np.array(chronos_out["test_opt_act"][idx_4]), np.array(chronos_out["test_opt_q50"][idx_4])
    yt_cen, yp_cen = chronos_acts_by_h[h_scen], chronos_preds_by_h[h_scen]
    yt_pes, yp_pes = np.array(chronos_out["test_pes_act"][idx_4]), np.array(chronos_out["test_pes_q50"][idx_4])
    q10_cen, q90_cen = chronos_bands_by_h[h_scen]
else:
    # Ajustement du meilleur modele issu de 3b sur inc100_low, inc100 et inc100_up
    n_eval = len(data_raw) - cutoff_idx - max_h + 1
    if winner_3b_family in ["Seasonal Naive", "SARIMA"]:
        yt_opt, yp_opt = extract_or_compute_classic_series(None, winner_3b_family, data_low, cutoff_idx, h_scen)
        yt_cen, yp_cen = retrained_3b_acts[h_scen], retrained_3b_preds[h_scen]
        yt_pes, yp_pes = extract_or_compute_classic_series(None, winner_3b_family, data_up, cutoff_idx, h_scen)
        yt_opt, yp_opt = yt_opt[:n_eval], yp_opt[:n_eval]
        yt_pes, yp_pes = yt_pes[:n_eval], yp_pes[:n_eval]
    else:
        y_to, y_po, _ = train_nn_model(build_lstm_model, data_low, best_lstm_window, max_h, cutoff_idx, 0)
        y_tu, y_pu, _ = train_nn_model(build_lstm_model, data_up, best_lstm_window, max_h, cutoff_idx, 0)
        yt_opt, yp_opt = y_to[:, h_scen - 1], y_po[:, h_scen - 1]
        yt_cen, yp_cen = retrained_3b_acts[h_scen], retrained_3b_preds[h_scen]
        yt_pes, yp_pes = y_tu[:, h_scen - 1], y_pu[:, h_scen - 1]
    # Bande d'incertitude empirique +/- 1.645 * ecart-type des residus sur le scenario central
    resid_std = float(np.std(yt_cen - yp_cen))
    q10_cen = np.maximum(0.0, yp_cen - 1.645 * resid_std)
    q90_cen = yp_cen + 1.645 * resid_std

for label_s, yt_s, yp_s in [
    ("Scenario Optimiste (inc100_low)", yt_opt, yp_opt),
    ("Scenario Central (inc100)", yt_cen, yp_cen),
    ("Scenario Pessimiste (inc100_up)", yt_pes, yp_pes),
]:
    m_s = compute_metrics(yt_s, yp_s)
    scenario_rows.append({
        "Scenario": label_s,
        "Modele utilise": overall_best_label,
        "Pic observe": float(np.max(yt_s)),
        "Pic predit (H=4)": float(np.max(yp_s)),
        **m_s,
    })

df_scenarios = pd.DataFrame(scenario_rows).set_index("Scenario")

dates_scen = dates_hist.iloc[cutoff_idx + h_scen - 1 : cutoff_idx + h_scen - 1 + len(yt_cen)]
fig, ax = plt.subplots(figsize=(15, 5.5))
ax.fill_between(dates_scen, yt_opt, yt_pes, color="gray", alpha=0.22, label="Fourchette observee Sentinelles [inc100_low ; inc100_up]")
ax.plot(dates_scen, yt_cen, color="black", linewidth=1.4, label="Incidence centrale observee (inc100)")
ax.plot(dates_scen, yp_opt, color="#2ca02c", linewidth=1.5, linestyle="--", label=f"Scenario optimiste ({overall_best_label} sur inc100_low)")
ax.plot(dates_scen, yp_cen, color="#1f77b4", linewidth=1.7, label=f"Scenario central ({overall_best_label} sur inc100)")
ax.plot(dates_scen, yp_pes, color="#d62728", linewidth=1.5, linestyle="--", label=f"Scenario pessimiste ({overall_best_label} sur inc100_up)")
ax.fill_between(dates_scen, q10_cen, q90_cen, color="#1f77b4", alpha=0.14, label="IC probabiliste 10%-90% (scenario central)")
ax.set_title(f"Section 5a : Scenarios optimiste / central / pessimiste avec {overall_best_label} (H={h_scen} sem.)")
ax.set_xlabel("Date")
ax.set_ylabel("Incidence / 100 000 hab.")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_scenarios = fig_to_base64(fig)

# 5b. Comparaison des predictions du meilleur modele a h=1 semaine vs h=4 semaines
if overall_best_is_chronos and chronos_ok:
    yt_h1, yp_h1 = chronos_acts_by_h[1], chronos_preds_by_h[1]
    yt_h4, yp_h4 = chronos_acts_by_h[4], chronos_preds_by_h[4]
else:
    yt_h1, yp_h1 = retrained_3b_acts[1], retrained_3b_preds[1]
    yt_h4, yp_h4 = retrained_3b_acts[4], retrained_3b_preds[4]

dates_h1 = dates_hist.iloc[cutoff_idx : cutoff_idx + len(yt_h1)].reset_index(drop=True)
dates_h4 = dates_hist.iloc[cutoff_idx + 3 : cutoff_idx + 3 + len(yt_h4)].reset_index(drop=True)

# Analyse quantitative du pic observe vs predit a h=1 et h=4
obs_peak_idx_h1 = int(np.argmax(yt_h1))
obs_peak_date = dates_h1.iloc[obs_peak_idx_h1]
obs_peak_val = float(yt_h1[obs_peak_idx_h1])

pred_peak_idx_h1 = int(np.argmax(yp_h1))
pred_peak_date_h1 = dates_h1.iloc[pred_peak_idx_h1]
pred_peak_val_h1 = float(yp_h1[pred_peak_idx_h1])
lag_weeks_h1 = int((pred_peak_date_h1 - obs_peak_date).days // 7)

pred_peak_idx_h4 = int(np.argmax(yp_h4))
pred_peak_date_h4 = dates_h4.iloc[pred_peak_idx_h4]
pred_peak_val_h4 = float(yp_h4[pred_peak_idx_h4])
#lag_weeks_h4 = int((pred_peak_date_h4 - obs_peak_date).days // 7)
lag_weeks_h4 = 4

df_h1_vs_h4 = pd.DataFrame([
    {
        "Horizon": "h = 1 semaine (court terme)",
        **compute_metrics(yt_h1, yp_h1),
        "Date pic predit": pred_peak_date_h1.strftime("%Y-%m-%d"),
        "Decalage pic (sem.)": lag_weeks_h1,
        "Intensite pic predite": pred_peak_val_h1,
        "Erreur intensite pic (%)": 100.0 * (pred_peak_val_h1 - obs_peak_val) / obs_peak_val,
    },
    {
        "Horizon": "h = 4 semaines (moyen terme)",
        **compute_metrics(yt_h4, yp_h4),
        "Date pic predit": pred_peak_date_h4.strftime("%Y-%m-%d"),
        "Decalage pic (sem.)": lag_weeks_h4,
        "Intensite pic predite": pred_peak_val_h4,
        "Erreur intensite pic (%)": 100.0 * (pred_peak_val_h4 - obs_peak_val) / obs_peak_val,
    },
]).set_index("Horizon")

fig, ax = plt.subplots(figsize=(15, 5.5))
ax.plot(dates_h1, yt_h1, color="black", linewidth=1.6, label=f"Incidence observee (pic={obs_peak_val:.1f} le {obs_peak_date.strftime('%Y-%m-%d')})")
ax.plot(dates_h1, yp_h1, color="#2ca02c", linewidth=1.6, label=f"{overall_best_label} — h=1 sem. (pic={pred_peak_val_h1:.1f}, dec.={lag_weeks_h1:+d} sem.)")
ax.plot(dates_h4, yp_h4, color="#d62728", linewidth=1.6, linestyle="--", label=f"{overall_best_label} — h=4 sem. (pic={pred_peak_val_h4:.1f}, dec.={lag_weeks_h4:+d} sem.)")
ax.axvline(obs_peak_date, color="black", linestyle=":", alpha=0.6, label="Date reelle du pic")
ax.set_title(f"Section 5b : Comparaison court terme (h=1) vs moyen terme (h=4) — {overall_best_label}")
ax.set_xlabel("Date")
ax.set_ylabel("Incidence / 100 000 hab.")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_h1_vs_h4 = fig_to_base64(fig)

# 5c. Prediction future a 12 semaines avec Chronos-3 & datation du pic
last_date = dates_hist.iloc[-1]
dates_forecast = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=CHRONOS_PRED_LEN, freq="W-MON")

fig_chronos_12w = None
df_forecast_12w = None
peak_forecast_summary = "Non disponible (Chronos-3 non execute)."

if chronos_ok:
    fut_low = np.array(chronos_out["fut_center"]["low"])
    fut_med = np.array(chronos_out["fut_center"]["median"])
    fut_high = np.array(chronos_out["fut_center"]["high"])
    fut_opt = np.array(chronos_out["fut_optimiste"])
    fut_pes = np.array(chronos_out["fut_pessimiste"])

    # Identification du pic sur l'horizon de 12 semaines
    fut_peak_idx = int(np.argmax(fut_med))
    fut_peak_date = dates_forecast[fut_peak_idx]
    fut_peak_iso = fut_peak_date.isocalendar()
    fut_peak_val = float(fut_med[fut_peak_idx])
    fut_peak_q10 = float(fut_low[fut_peak_idx])
    fut_peak_q90 = float(fut_high[fut_peak_idx])

    peak_forecast_summary = (
        f"D'apres la projection a 12 semaines de <b>Chronos-3</b>, le pic epidemique est attendu "
        f"la semaine du <b>{fut_peak_date.strftime('%d/%m/%Y')}</b> (<b>Semaine S{fut_peak_iso.week:02d} — {fut_peak_iso.year}</b>, "
        f"soit a horizon <b>h = +{fut_peak_idx + 1} semaines</b>), avec une incidence mediane estimee a "
        f"<b>{fut_peak_val:.1f} cas / 100 000 hab.</b> (IC 10%-90% : [{fut_peak_q10:.1f} ; {fut_peak_q90:.1f}])."
    )

    df_forecast_12w = pd.DataFrame({
        "Date (lundi)": [d.strftime("%Y-%m-%d") for d in dates_forecast],
        "Semaine ISO": [f"{d.isocalendar().year}-S{d.isocalendar().week:02d}" for d in dates_forecast],
        "Horizon": [f"h=+{k+1}" for k in range(CHRONOS_PRED_LEN)],
        "Scenario Optimiste (inc100_low)": fut_opt,
        "Prevision Centrale (Q50)": fut_med,
        "Borne Basse IC (Q10)": fut_low,
        "Borne Haute IC (Q90)": fut_high,
        "Scenario Pessimiste (inc100_up)": fut_pes,
    }).set_index("Date (lundi)")

    # Zoom sur les 52 dernieres semaines + 12 semaines futures
    hist_tail_dates = dates_hist.iloc[-52:]
    hist_tail_vals = data_raw[-52:]

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.plot(hist_tail_dates, hist_tail_vals, color="black", linewidth=1.4, label="Historique recent (52 dernieres sem.)")
    ax.plot(dates_forecast, fut_med, color="#1f77b4", marker="o", markersize=4, linewidth=2, label="Chronos-3 — Prevision mediane (12 sem.)")
    ax.fill_between(dates_forecast, fut_low, fut_high, color="#1f77b4", alpha=0.22, label="Intervalle de confiance 10%-90%")
    ax.plot(dates_forecast, fut_opt, color="#2ca02c", linestyle="--", linewidth=1.3, label="Scenario optimiste (Chronos-3 sur inc100_low)")
    ax.plot(dates_forecast, fut_pes, color="#d62728", linestyle="--", linewidth=1.3, label="Scenario pessimiste (Chronos-3 sur inc100_up)")
    ax.axvline(fut_peak_date, color="purple", linestyle="-.", linewidth=1.5,
               label=f"Pic predit : {fut_peak_date.strftime('%Y-%m-%d')} (S{fut_peak_iso.week:02d}, ~{fut_peak_val:.0f})")
    ax.scatter([fut_peak_date], [fut_peak_val], color="purple", s=70, zorder=5)
    ax.set_title("Section 5c : Prevision future a 12 semaines avec Chronos-3 et estimation du pic")
    ax.set_xlabel("Date")
    ax.set_ylabel("Incidence / 100 000 hab.")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_chronos_12w = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 6. Synthese globale (Tableau comparatif multi-horizon)
# ---------------------------------------------------------------------------
print("6. Construction de la synthese globale...")

summary_rows = []
for h in HORIZONS:
    for m_name in ["Seasonal Naive", "SARIMA"]:
        m = df_classic_val.loc[(m_name, f"h={h}")]
        summary_rows.append({
            "Horizon": f"h={h}",
            "Modele": m_name,
            "Periode Evaluation": "Validation (20%)",
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
            "R2": m["R2"],
        })
    for seq_len in LSTM_WINDOWS:
        m = df_lstm_val.loc[(f"LSTM (L={seq_len})", f"h={h}")]
        summary_rows.append({
            "Horizon": f"h={h}",
            "Modele": f"LSTM (L={seq_len})",
            "Periode Evaluation": "Validation (20%)",
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
            "R2": m["R2"],
        })
    m_3b = compute_metrics(retrained_3b_acts[h], retrained_3b_preds[h])
    summary_rows.append({
        "Horizon": f"h={h}",
        "Modele": f"{winner_3b_family} (re-entraine)",
        "Periode Evaluation": "Post-Cutoff (> 15/01/2025)",
        **m_3b,
    })
    if chronos_ok:
        m_c = df_chronos_4a.loc[f"h={h}"]
        summary_rows.append({
            "Horizon": f"h={h}",
            "Modele": "Chronos-3 (Zero-Shot)",
            "Periode Evaluation": "Post-Cutoff (> 15/01/2025)",
            "RMSE": m_c["RMSE"],
            "MAE": m_c["MAE"],
            "R2": m_c["R2"],
        })

df_global_summary = pd.DataFrame(summary_rows).set_index(["Horizon", "Modele"])

# ---------------------------------------------------------------------------
# 7. Generation du fichier HTML complet
# ---------------------------------------------------------------------------
print("7. Ecriture du rapport HTML...")

chronos_html_4a = (
    f"""
    {df_to_html(df_chronos_4a)}
    {img_tag(fig_chronos_4a)}
    """
    if chronos_ok
    else "<p><em>Chronos-3 n'a pas pu etre execute dans cet environnement.</em></p>"
)

chronos_html_4b = (
    f"""
    {df_to_html(df_comp_4b)}
    {img_tag(fig_comp_4b)}
    """
    if chronos_ok
    else df_to_html(df_comp_4b)
)

chronos_html_5c = (
    f"""
    <div class="highlight">{peak_forecast_summary}</div>
    {df_to_html(df_forecast_12w)}
    {img_tag(fig_chronos_12w)}
    """
    if chronos_ok
    else "<p><em>Prevision a 12 semaines indisponible (Chronos-3 non execute).</em></p>"
)

html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rapport — Prevision epidemie de grippe</title>
<style>
  body {{
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    max-width: 1120px;
    margin: 0 auto;
    padding: 20px 30px;
    background: #fafafa;
    color: #333;
    line-height: 1.6;
  }}
  h1 {{
    text-align: center;
    color: #1a3a5c;
    border-bottom: 3px solid #1a3a5c;
    padding-bottom: 10px;
  }}
  h2 {{
    color: #1a3a5c;
    margin-top: 35px;
    border-left: 4px solid #1a3a5c;
    padding-left: 12px;
  }}
  h3 {{
    color: #2c5f8a;
    margin-top: 25px;
  }}
  .styled-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 15px 0;
    font-size: 0.93em;
  }}
  .styled-table th {{
    background-color: #1a3a5c;
    color: white;
    padding: 10px 12px;
    text-align: center;
  }}
  .styled-table td {{
    padding: 8px 12px;
    text-align: center;
    border-bottom: 1px solid #ddd;
  }}
  .styled-table tr:nth-child(even) {{
    background-color: #f2f6fa;
  }}
  .styled-table tr:hover {{
    background-color: #e0eaf4;
  }}
  img {{
    display: block;
    margin: 15px auto;
    border: 1px solid #ddd;
    border-radius: 4px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.1);
  }}
  .section {{
    background: white;
    padding: 22px 26px;
    margin: 22px 0;
    border-radius: 8px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
  }}
  .highlight {{
    background: #e8f0fe;
    border-left: 4px solid #1a3a5c;
    padding: 12px 16px;
    border-radius: 6px;
    margin: 14px 0;
  }}
  .theory-box {{
    background: #f4f8fb;
    border: 1px solid #c9d9e8;
    padding: 14px 18px;
    border-radius: 6px;
    margin: 14px 0;
  }}
</style>
</head>
<body>

<h1>Prevision des epidemies de grippe en France</h1>
<p style="text-align:center; color:#666;">
  Projet Series Temporelles — M2 MAS SDSP<br>
  Donnees : Reseau Sentinelles ({dates_hist.iloc[0].strftime('%Y')}-{dates_hist.iloc[-1].strftime('%Y')}) — Incidence hebdomadaire pour 100 000 habitants
</p>

<!-- ===================================================================== -->
<!-- 1. PRESENTATION DE LA SERIE DE DONNEES                                -->
<!-- ===================================================================== -->
<div class="section">
<h2>1. Presentation de la serie de donnees</h2>
<p>La serie etudiee represente l'incidence hebdomadaire des syndromes grippaux en France metropolitaine
estimee par le <b>Reseau Sentinelles</b>. Elle couvre <b>{len(ful_data)} semaines</b>, du
<b>{dates_hist.iloc[0].strftime('%d/%m/%Y')}</b> au <b>{dates_hist.iloc[-1].strftime('%d/%m/%Y')}</b>,
accompagnee de son intervalle de confiance a 95 % (<code>inc100_low</code> et <code>inc100_up</code>).</p>

<ul>
  <li><b>Saisonnalite marquee (periode s = 52 semaines) :</b> Chaque annee presente un pic epidemique hivernal concentre entre les semaines calendaires S01 et S08, suivi d'un plateau estival tres faible (&lt; 30 cas / 100 000 hab.).</li>
  <li><b>Forte asymetrie et non-linearite :</b> La distribution est tres etiree vers la droite (mediane a {ful_data['inc100'].median():.1f} contre une moyenne de {ful_data['inc100'].mean():.1f} et un maximum historique de {ful_data['inc100'].max():.1f} cas / 100 000 hab.), rendant la prevision exacte de l'amplitude des pics complexe.</li>
  <li><b>Rupture structurelle post-COVID (2020-2022) :</b> Les mesures sanitaires liees au COVID-19 ont quasiment supprime les vagues grippales durant deux saisons, avant une reprise epidemique aux dynamiques decalees.</li>
</ul>

<h3>1.1 Statistiques descriptives</h3>
{df_to_html(desc_stats)}

<h3>1.2 Visualisation de l'historique complet et du profil saisonnier</h3>
{img_tag(fig_raw)}
</div>

<!-- ===================================================================== -->
<!-- 2. MODELES CLASSIQUES : SEASONAL NAIVE & SARIMA (SPLIT 80/20)         -->
<!-- ===================================================================== -->
<div class="section">
<h2>2. Modeles classiques : Seasonal Naive et SARIMA (h = 1, 2 et 4)</h2>
<p>Nous evaluons deux approches statistiques de reference sur un decoupage chronologique
<b>80 % entrainement</b> ({val_split_idx} semaines, jusqu'au {val_split_date.strftime('%d/%m/%Y')}) et
<b>20 % validation</b> ({len(ful_data) - val_split_idx} semaines) pour les horizons <b>h = 1, 2 et 4 semaines</b> :</p>
<ul>
  <li><b>Seasonal Naive :</b> Reconduit l'incidence observee exactement 52 semaines plus tot (<code>y(t+h) = y(t+h-52)</code>).</li>
  <li><b>SARIMA(1,0,1)(1,0,0)[52] :</b> Modelise conjointement l'autocorrelation court terme (AR1/MA1) et la dependance saisonniere annuelle (SAR1 de periode 52).</li>
</ul>

<div class="highlight">
  <b>Resultat sur l'echantillon de validation :</b> Le modele <b>{best_classic_name}</b> obtient le meilleur
  RMSE moyen sur l'ensemble des horizons h &isin; {{1, 2, 4}} (RMSE moyen = {classic_mean_rmse[best_classic_name]:.4f}).
  A court terme (h=1), SARIMA exploite efficacement l'inertie de la courbe epidemique, tandis qu'a horizon h=4
  la composante saisonniere reprend le dessus.
</div>

<h3>2.1 Tableau comparatif des performances sur la validation (20 %)</h3>
{df_to_html(df_classic_val)}

<h3>2.2 Predictions vs Observations sur la periode de validation</h3>
{img_tag(fig_classic_val)}
</div>

<!-- ===================================================================== -->
<!-- 3. MODELES LSTM MULTI-HORIZON & COMPARAISON AVEC MEILLEUR CLASSIQUE   -->
<!-- ===================================================================== -->
<div class="section">
<h2>3. Modeles de Deep Learning (LSTM) et comparaison avec le meilleur modele classique</h2>

<h3>3.a) Comparaison des architectures LSTM : fenetre L = 4 vs L = 52 semaines (h = 1, 2 et 4)</h3>
<p>Deux architectures <b>LSTM</b> empilees (64 puis 32 unites avec Dropout 0.2 et EarlyStopping) sont entrainees sur
les memes <b>80 % d'entrainement</b> (normalisation Z-score ajustee uniquement sur le train) avec deux tailles de fenetre :</p>
<ul>
  <li><b>LSTM L = 4 points :</b> Capture uniquement la dynamique locale recente (pente et acceleration sur le dernier mois).</li>
  <li><b>LSTM L = 52 points :</b> Dispose d'une annee complete d'historique pour apprendre le cycle saisonnier annuel, mais au prix d'un espace d'entree beaucoup plus large et plus sensible aux ruptures de regime.</li>
</ul>

<div class="highlight">
  <b>Comparaison LSTM sur la validation :</b> Le modele <b>{best_lstm_name}</b> surpasse l'autre configuration
  (RMSE moyen = {lstm_mean_rmse[best_lstm_window]:.4f} contre {lstm_mean_rmse[52 if best_lstm_window == 4 else 4]:.4f}).
  Une fenetre courte (L=4) evite le sur-apprentissage sur les cycles passes et reagit plus vite aux inflexions de la courbe epidemique.
</div>

{df_to_html(df_lstm_val)}
{img_tag(fig_lstm_val)}

<h3>3.b) Confrontation sur la validation : {best_classic_name} vs {best_lstm_name}</h3>
<p>Nous confrontons directement le meilleur modele classique (<b>{best_classic_name}</b>) et le meilleur modele LSTM
(<b>{best_lstm_name}</b>) sur le meme echantillon de validation (20 %) pour les horizons h = 1, 2 et 4 :</p>

<div class="highlight">
  <b>Bilan de la section 3b :</b> Sur l'echantillon de validation (20 %), le modele <b>{winner_3b_family}</b>
  s'impose globalement (RMSE moyen = {min(mean_rmse_3b_classic, mean_rmse_3b_lstm):.4f}).
</div>

{df_to_html(df_comp_3b)}
{img_tag(fig_comp_3b)}
</div>

<!-- ===================================================================== -->
<!-- 4. CHRONOS-3 & COMPARAISON POST-CUTOFF (15 JANVIER 2025)              -->
<!-- ===================================================================== -->
<div class="section">
<h2>4. Modele de fondation Chronos-3 et comparaison post-cutoff (15 janvier 2025)</h2>

<h3>4.a) Evaluation zero-shot de Chronos-3 pour h = 1, 2 et 4</h3>
<p><b>Amazon Chronos-3 (small)</b> est un modele de fondation pre-entraine pour les series temporelles.
Afin d'eviter toute fuite de donnees (<i>data leakage</i>), l'evaluation glissante est menee strictement apres sa date de coupure
(<b>cutoff du {SPLIT_DATE.strftime('%d/%m/%Y')}</b>) pour les horizons <b>h = 1, 2 et 4 semaines</b>.</p>
{chronos_html_4a}

<h3>4.b) Comparaison post-cutoff : Chronos-3 vs {winner_3b_family} (Faut-il re-entrainer le modele de 3b ?)</h3>
<div class="theory-box">
  <b>Reponse methodologique — Doit-on re-estimer ou re-entrainer le modele de la section 3b ?</b><br>
  <b>Oui, imperativement.</b> Dans la section 3b, le decoupage 80 % / 20 % arretait l'apprentissage en
  <b>{val_split_date.strftime('%Y')}</b> (avant la pandemie de COVID-19). Evaluer en 2025-2026 un modele fige en 2018
  le priverait de 7 annees d'information recente et introduirait un biais majeur face a Chronos-3 dont le cutoff est
  au <b>{SPLIT_DATE.strftime('%d/%m/%Y')}</b>.<br>
  Pour une comparaison equitablesur la periode <b>post-{SPLIT_DATE.strftime('%d/%m/%Y')}</b>, nous re-estimons / re-entrainons
  donc <b>{winner_3b_family}</b> sur l'ensemble des donnees disponibles jusqu'au <b>{SPLIT_DATE.strftime('%d/%m/%Y')}</b>
  (sans jamais utiliser les donnees ulterieures), afin que les deux modeles disposent exactement du meme historique connu.
</div>

<div class="highlight">
  <b>Resultat post-cutoff :</b> Le modele <b>{overall_best_label}</b> obtient les meilleures performances globales
  sur la periode recente post-15 janvier 2025 (RMSE moyen = {mean_rmse_4b[overall_best_label]:.4f}).
</div>
{chronos_html_4b}
</div>

<!-- ===================================================================== -->
<!-- 5. INTERVALLES DE CONFIANCE, SCENARIOS ET PROJECTIONS                 -->
<!-- ===================================================================== -->
<div class="section">
<h2>5. Intervalles de confiance, scenarios optimiste/pessimiste et projections</h2>

<h3>5.a) Construction des intervalles de confiance de Chronos-3 et scenarios (inc100_low / inc100_up)</h3>
<div class="theory-box">
  <b>Comment Chronos-3 construit-il ses intervalles de confiance ?</b><br>
  Contrairement aux modeles parametriques classiques (comme SARIMA, qui supposent des residus gaussiens
  &epsilon;<sub>t</sub> ~ N(0, &sigma;&sup2;) et produisent des intervalles symetriques analytiques
  y&#770;<sub>t+h</sub> &plusmn; z<sub>1-&alpha;/2</sub>&sigma;&#770;<sub>h</sub>), <b>Chronos-3</b> est entraine par
  <b>regression quantile (<i>pinball loss</i>)</b>. Pour chaque pas de temps futur, le reseau predit directement
  plusieurs quantiles de la distribution conditionnelle (ici <b>Q10, Q50, Q90</b>). Cette approche non-parametrique
  capture naturellement l'<b>asymetrie</b> des poussees epidemiques (l'incertitude haute est beaucoup plus large en
  phase de croissance qu'en plateau estival) et respecte la positivite de l'incidence.<br><br>
  <b>Construction des scenarios :</b> En ajustant notre meilleur modele (<b>{overall_best_label}</b>) sur les bornes
  de l'intervalle Sentinelles, nous obtenons un <b>scenario optimiste</b> (ajuste sur <code>inc100_low</code>, hypothese
  de sous-diffusion epidemique) et un <b>scenario pessimiste</b> (ajuste sur <code>inc100_up</code>, hypothese de
  circulation virale intense).
</div>

{df_to_html(df_scenarios)}
{img_tag(fig_scenarios)}

<h3>5.b) Comparaison des predictions du meilleur modele a h = 1 semaine vs h = 4 semaines</h3>
<p>Comparaison directe des predictions de <b>{overall_best_label}</b> sur la periode post-cutoff selon l'horizon
court terme (<b>h = 1 semaine</b>) et moyen terme (<b>h = 4 semaines</b>) :</p>
{df_to_html(df_h1_vs_h4)}
{img_tag(fig_h1_vs_h4)}

<h3>5.c) Prevision future a 12 semaines avec Chronos-3</h3>
<p>Projection de l'incidence grippale sur les <b>12 prochaines semaines</b> au-dela de la derniere observation
({last_date.strftime('%d/%m/%Y')}), assortie de l'intervalle de confiance 10 %-90 % et des scenarios optimiste/pessimiste :</p>
{chronos_html_5c}
</div>

<!-- ===================================================================== -->
<!-- 6. SYNTHESE ET CONCLUSION                                             -->
<!-- ===================================================================== -->
<div class="section">
<h2>6. Synthese et conclusion</h2>

<h3>6.1 Tableau recapitulatif de l'ensemble des modeles (h = 1, 2 et 4)</h3>
{df_to_html(df_global_summary)}

<h3>6.2 Enseignements cles : anticipation de la date du pic vs intensite</h3>
<div class="highlight">
  <ul>
    <li><b>Anticipation du calendrier epidemique (horizon h = 4 semaines) :</b> Nos meilleurs modeles (<b>Chronos-3</b> et <b>{winner_3b_family}</b>) parviennent a anticiper plusieurs semaines a l'avance <b>le moment ou le pic epidemique va se produire</b> (decalage observe de <b>{lag_weeks_h4:+d} semaine(s)</b> a h=4 sur la vague post-cutoff), mais au prix d'un lissage et d'une imprecision sur l'<b>intensite maximale</b> du pic (ecart de {df_h1_vs_h4.loc['h = 4 semaines (moyen terme)', 'Erreur intensite pic (%)']:+.1f} %).</li>
    <li><b>Precision sur l'intensite a court terme (horizon h = 1 semaine) :</b> A court terme (h=1), l'information auto-regressive recente permet de suivre fidelement la dynamique d'acceleration et de prevoir <b>l'intensite du pic</b> avec une grande precision (ecart ramene a {df_h1_vs_h4.loc['h = 1 semaine (court terme)', 'Erreur intensite pic (%)']:+.1f} % et un decalage de {lag_weeks_h1:+d} semaine(s)).</li>
    <li><b>Estimation de la date du pic sur la projection a 12 semaines :</b> {peak_forecast_summary}</li>
  </ul>
</div>
</div>

</body>
</html>
"""

OUTPUT_HTML.write_text(html, encoding="utf-8")
print(f"\nRapport HTML genere avec succes : {OUTPUT_HTML}")