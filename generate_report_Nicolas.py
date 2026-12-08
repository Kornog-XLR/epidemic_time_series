"""
Generateur de rapport HTML pour le projet de prevision de grippe.
Entraine tous les modeles (Naive, SARIMA, RF, LightGBM, RNN, LSTM, Chronos-3)
et produit un fichier rapport_grippe.html avec figures et tableaux.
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

# ---------------------------------------------------------------------------
# Ajout du path pour importer timeseries.py
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "epidemic_time_series"))

from timeseries import (
    TimeSeriesSeasonalNaive,
    TimeSeriesSARIMA,
    TimeSeriesRandomForest,
    TimeSeriesLGBM,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH = PROJECT_ROOT / "data" / "incidence-sd-grippal.csv"
OUTPUT_HTML = PROJECT_ROOT / "rapport_grippe_Nicolas.html"

FORECAST_HORIZON = 4
ALPHA = 0.05
LAGS = [1, 2, 3, 4, 52]
EXCLUDE = ["inc100_low", "inc100_up"]

SPLIT_DATE = pd.Timestamp("2025-01-15") #CutOff Date Chronos 3

SEQ_LENGTH = 4
LSTM_REF_SEQ_LENGTH = 52

RNN_LSTM_HORIZONS = [1, 2, 3, 4]
EPOCHS = 500
CHRONOS_PRED_LEN = 12

POST_COVID_DATE = pd.Timestamp("2022-01-01")
LSTM_SEQ_LENGTHS = [4, 8, 12, 26, 52]
SELECTION_METRIC = "RMSE"  # Parmis "RMSE", "MAE" ou "R2"

# ---------------------------------------------------------------------------
# Helpers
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
    return df.to_html(classes="styled-table", float_format="%.4f", border=0)

# ---------------------------------------------------------------------------
# 0. Chargement des donnees
# ---------------------------------------------------------------------------

# Dans la section 0. Chargement des donnees :
print("Chargement des donnees...")
ful_data = pd.read_csv(DATA_PATH)
ful_data["date"] = pd.to_datetime(ful_data["date"])
ful_data = ful_data.sort_values("date").reset_index(drop=True)
data_raw = np.array(ful_data["inc100"].to_list())

# Indice du premier point strictement apres le 15 janvier 2025
split_idx = int((ful_data["date"] <= SPLIT_DATE).sum())

# Indice post-COVID
start_2022_idx = int((ful_data["date"] < POST_COVID_DATE).sum())

# Ratio equivalent pour les classes de timeseries.py
TRAIN_RATIO = split_idx / len(ful_data)
# Ratio ajuste si create_lags() supprime les max(LAGS)=52 premieres lignes avant le split
TRAIN_RATIO_LAGGED = (split_idx - max(LAGS)) / (len(ful_data) - max(LAGS))

# ---------------------------------------------------------------------------
# 1. Serie temporelle brute
# ---------------------------------------------------------------------------
print("Figure serie brute...")
fig, ax = plt.subplots(figsize=(15, 4))
ax.plot(ful_data["date"], ful_data["inc100"], linewidth=0.9, color="tab:blue", label="inc100")
ax.fill_between(ful_data["date"], ful_data["inc100_low"], ful_data["inc100_up"], alpha=0.2, label="IC")
ax.set_title("Incidence hebdomadaire du syndrome grippal (France metropolitaine)")
ax.set_xlabel("Date")
ax.set_ylabel("Incidence / 100 000 hab.")
ax.legend()
ax.grid(True, alpha=0.3)
fig_raw = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 2. Modeles classiques (Naive, SARIMA, RF, LightGBM)
# ---------------------------------------------------------------------------
print("Entrainement des modeles classiques...")

naive = TimeSeriesSeasonalNaive(
    ful_data, target_name="inc100", train_size=TRAIN_RATIO,
    forecast_horizon=FORECAST_HORIZON, exclude_cols=EXCLUDE
).fit()
m_naive = naive.evaluate(alpha=ALPHA)

sarima = TimeSeriesSARIMA(
    ful_data, target_name="inc100", train_size=TRAIN_RATIO,
    forecast_horizon=FORECAST_HORIZON, order=(1, 0, 1), seasonal_order=(1, 0, 0, 52),
    exclude_cols=EXCLUDE
).fit()
m_sarima = sarima.evaluate(alpha=ALPHA)

rf = TimeSeriesRandomForest(
    ful_data, target_name="inc100", train_size=TRAIN_RATIO_LAGGED,
    forecast_horizon=FORECAST_HORIZON, exclude_cols=EXCLUDE
).create_lags(lags=LAGS).fit()
m_rf = rf.evaluate(alpha=ALPHA)

lgbm = TimeSeriesLGBM(
    ful_data, target_name="inc100", train_size=TRAIN_RATIO_LAGGED,
    forecast_horizon=FORECAST_HORIZON, exclude_cols=EXCLUDE
).create_lags(lags=LAGS).fit(alpha=ALPHA)
m_lgbm = lgbm.evaluate(alpha=ALPHA)

# Figure comparaison 4 modeles classiques
fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, sharey=True)
models_classic = [
    (naive, "1. Naif Saisonnier"),
    (sarima, "2. SARIMA"),
    (rf, "3. Random Forest"),
    (lgbm, "4. LightGBM"),
]
for ax, (model, label) in zip(axes.flat, models_classic):
    model.plot_predictions(alpha=ALPHA, n_train_tail=52, ax=ax, title=f"{label} (H={FORECAST_HORIZON} sem.)")
plt.tight_layout()
fig_classic = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 3. RNN & LSTM multi-horizon
# ---------------------------------------------------------------------------
print("Entrainement RNN & LSTM...")
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, SimpleRNN
from tensorflow.keras.models import Sequential

np.random.seed(1)
tf.random.set_seed(1)

data_mean = data_raw[:split_idx].mean()
data_std = data_raw[:split_idx].std()
data_norm = (data_raw - data_mean) / data_std


def build_data_seq(data, seq_length, forecast_horizon=1):
    X, y = [], []
    for t in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[t:t + seq_length])
        y.append(data[t + seq_length:t + seq_length + forecast_horizon])
    return np.array(X), np.array(y)


def build_rnn_model(input_shape, forecast_horizon):
    model = Sequential([
        SimpleRNN(64, activation='relu', input_shape=input_shape, return_sequences=True),
        SimpleRNN(32, activation='relu'),
        Dropout(0.2),
        Dense(forecast_horizon)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def build_lstm_model(input_shape, forecast_horizon):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(forecast_horizon)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def train_nn_model(builder, raw_series, seq_length, forecast_horizon, split_idx, start_idx=0, epochs=EPOCHS):
    np.random.seed(1)
    tf.random.set_seed(1)

    # Normalisation calculee uniquement sur la fenetre d'entrainement
    train_slice = raw_series[start_idx:split_idx]
    mean_val = train_slice.mean()
    std_val = train_slice.std()
    data_sub_norm = (raw_series[start_idx:] - mean_val) / std_val

    X, y = build_data_seq(data_sub_norm, seq_length, forecast_horizon)
    X = X.reshape(-1, seq_length, 1)

    # Decoupage cale sur split_idx (> 2025-01-15) quel que soit start_idx ou seq_length
    local_split = split_idx - start_idx
    test_start = local_split - seq_length
    train_end = test_start - forecast_horizon + 1

    X_train, X_test = X[:train_end], X[test_start:]
    y_train, y_test = y[:train_end], y[test_start:]

    model = builder((seq_length, 1), forecast_horizon)
    es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=32,
                        validation_split=0.2, callbacks=[es], verbose=0)
    yhat = model.predict(X_test, verbose=0)

    # Retour direct des valeurs denormalisees (echelle inc100)
    y_test_real = y_test * std_val + mean_val
    yhat_real = yhat * std_val + mean_val
    return y_test_real, yhat_real, history


rnn_results = {}
lstm_results = {}

for h in RNN_LSTM_HORIZONS:
    print(f"  RNN  h={h}...")
    y_test_rnn, yhat_rnn, hist_rnn = train_nn_model(
        build_rnn_model, data_raw, SEQ_LENGTH, h, split_idx, start_idx=0
    )
    rnn_results[h] = (y_test_rnn, yhat_rnn, hist_rnn)

    print(f"  LSTM h={h}...")
    y_test_lstm, yhat_lstm, hist_lstm = train_nn_model(
        build_lstm_model, data_raw, LSTM_REF_SEQ_LENGTH, h, split_idx, start_idx=start_2022_idx
    )
    lstm_results[h] = (y_test_lstm, yhat_lstm, hist_lstm)

# Tableau de performances RNN / LSTM par horizon
rnn_perf_rows = []
lstm_perf_rows = []

for h in RNN_LSTM_HORIZONS:
    for name, results, rows in [("RNN", rnn_results, rnn_perf_rows), ("LSTM", lstm_results, lstm_perf_rows)]:
        y_test, yhat, _ = results[h]

        yt = y_test[:, h - 1]
        yp = yhat[:, h - 1]

        rows.append({
            "Horizon": f"h={h}",
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE": float(mean_absolute_error(yt, yp)),
            "R2": float(r2_score(yt, yp)),
        })

df_rnn_perf = pd.DataFrame(rnn_perf_rows).set_index("Horizon")
df_lstm_perf = pd.DataFrame(lstm_perf_rows).set_index("Horizon")

# Figure RNN multi-horizon
fig_rnn_horizons, axes = plt.subplots(len(RNN_LSTM_HORIZONS), 1,
                                       figsize=(13, 3.5 * len(RNN_LSTM_HORIZONS)), sharex=True)
if len(RNN_LSTM_HORIZONS) == 1:
    axes = [axes]
for i, h in enumerate(RNN_LSTM_HORIZONS):
    ax = axes[i]
    y_test, yhat, _ = rnn_results[h]

    yt = y_test[:, h - 1]
    yp = yhat[:, h - 1]

    mse_h = mean_squared_error(yt, yp)
    r2_h = r2_score(yt, yp)
    ax.plot(yt, label="Observe", color="#1f77b4")
    ax.plot(yp, label="Prediction RNN", color="red")
    ax.set_title(f"RNN  -  h={h}  |  MSE={mse_h:.2f}  |  R2={r2_h:.3f}")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_rnn_hz = fig_to_base64(fig_rnn_horizons)

# Figure LSTM multi-horizon
fig_lstm_horizons, axes = plt.subplots(len(RNN_LSTM_HORIZONS), 1,
                                        figsize=(13, 3.5 * len(RNN_LSTM_HORIZONS)), sharex=True)
if len(RNN_LSTM_HORIZONS) == 1:
    axes = [axes]
for i, h in enumerate(RNN_LSTM_HORIZONS):
    ax = axes[i]
    y_test, yhat, _ = lstm_results[h]

    yt = y_test[:, h - 1]
    yp = yhat[:, h - 1]

    mse_h = mean_squared_error(yt, yp)
    r2_h = r2_score(yt, yp)
    ax.plot(yt, label="Observe", color="#1f77b4")
    ax.plot(yp, label="Prediction LSTM", color="green")
    ax.set_title(f"LSTM  -  h={h}  |  MSE={mse_h:.2f}  |  R2={r2_h:.3f}")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_lstm_hz = fig_to_base64(fig_lstm_horizons)

# ---------------------------------------------------------------------------
# 3bis. Benchmark LSTM : Seq_Length x Dataset (Complet vs Post-COVID 2022)
# ---------------------------------------------------------------------------
print("Benchmark LSTM (Seq_Length & Datasets)...")

datasets_lstm = {
    "Complet (1984-2025)": 0,
    "Post-COVID (2022-2025)": start_2022_idx,
}

lstm_exp_rows = []
lstm_exp_preds = {}

for ds_name, start_idx in datasets_lstm.items():
    for seq_len in LSTM_SEQ_LENGTHS:
        print(f"  LSTM | {ds_name} | seq_length={seq_len}...")
        y_test_exp, yhat_exp, _ = train_nn_model(
            build_lstm_model,
            data_raw,
            seq_length=seq_len,
            forecast_horizon=FORECAST_HORIZON,
            split_idx=split_idx,
            start_idx=start_idx,
        )
        yt = y_test_exp[:, FORECAST_HORIZON - 1]
        yp = yhat_exp[:, FORECAST_HORIZON - 1]

        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        mae = float(mean_absolute_error(yt, yp))
        r2 = float(r2_score(yt, yp))

        lstm_exp_rows.append({
            "Dataset": ds_name,
            "Seq_Length": seq_len,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
        })
        lstm_exp_preds[(ds_name, seq_len)] = (yt, yp)

df_lstm_exp = pd.DataFrame(lstm_exp_rows)

# Selection automatique du meilleur modele selon SELECTION_METRIC
ascending = SELECTION_METRIC in ["RMSE", "MAE"]
df_lstm_exp_sorted = df_lstm_exp.sort_values(by=SELECTION_METRIC, ascending=ascending).reset_index(drop=True)
best_lstm_cfg = df_lstm_exp_sorted.iloc[0]
best_ds = best_lstm_cfg["Dataset"]
best_seq = int(best_lstm_cfg["Seq_Length"])
yt_best, yp_best = lstm_exp_preds[(best_ds, best_seq)]

print(f"  -> Meilleur LSTM : {best_ds}, seq_length={best_seq} ({SELECTION_METRIC}={best_lstm_cfg[SELECTION_METRIC]:.4f})")

fig_exp, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Panneau 1 : Metrique en fonction de seq_length pour chaque dataset
for ds_name in datasets_lstm.keys():
    sub = df_lstm_exp[df_lstm_exp["Dataset"] == ds_name].sort_values("Seq_Length")
    ax1.plot(sub["Seq_Length"], sub[SELECTION_METRIC], marker="o", linewidth=2, label=ds_name)

ax1.set_title(f"LSTM — {SELECTION_METRIC} selon Seq_Length (H={FORECAST_HORIZON})")
ax1.set_xlabel("Seq_Length (semaines)")
ax1.set_ylabel(SELECTION_METRIC)
ax1.set_xticks(LSTM_SEQ_LENGTHS)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Panneau 2 : Predictions du meilleur modele sur le jeu de test (> 2025-01-15)
eval_dates = ful_data["date"].iloc[split_idx + FORECAST_HORIZON - 1 : split_idx + FORECAST_HORIZON - 1 + len(yt_best)]
ax2.plot(eval_dates, yt_best, color="black", linewidth=1.3, label="Observe (test)")
ax2.plot(eval_dates, yp_best, color="green", linewidth=1.6, linestyle="--",
         label=f"Meilleur LSTM ({best_ds}, L={best_seq})")
ax2.set_title(f"Meilleur modele selectionne ({SELECTION_METRIC}={best_lstm_cfg[SELECTION_METRIC]:.2f})")
ax2.set_xlabel("Date")
ax2.set_ylabel("Incidence / 100 000 hab.")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig_lstm_benchmark = fig_to_base64(fig_exp)

# ---------------------------------------------------------------------------
# 4. Chronos-3 (via sous-processus pour eviter conflit TF/PyTorch)
# ---------------------------------------------------------------------------
print("Entrainement Chronos-3 (sous-processus)...")

# Script Chronos : prevision future 52 sem + evaluation glissante multi-horizon
chronos_script = """\
import json, sys
import numpy as np
import torch
from chronos import Chronos3Pipeline

data = json.loads(sys.argv[1])
future_pred_len = int(sys.argv[2])
forecast_horizon = int(sys.argv[3])
train_size = int(sys.argv[4])

data = np.array(data)
pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")

# 1) Prevision future (52 sem)
context_full = torch.tensor(data, dtype=torch.float32).reshape(1, 1, -1)
with torch.no_grad():
    quantiles, _ = pipe.predict_quantiles(
        context_full, prediction_length=future_pred_len, quantile_levels=[0.1, 0.5, 0.9]
    )
q = quantiles[0][0]

# 2) Evaluation glissante multi-horizon sur la partie test
test_data = data[train_size:]
preds = [[] for _ in range(forecast_horizon)]
acts = [[] for _ in range(forecast_horizon)]

for i in range(len(test_data) - forecast_horizon + 1):
    context_end = train_size + i
    ctx = torch.tensor(data[:context_end], dtype=torch.float32).reshape(1, 1, -1)
    with torch.no_grad():
        q_test, _ = pipe.predict_quantiles(
            ctx, prediction_length=forecast_horizon, quantile_levels=[0.1, 0.5, 0.9]
        )
    median_pred = q_test[0][0][:, 1].numpy()
    for h in range(forecast_horizon):
        preds[h].append(float(median_pred[h]))
        acts[h].append(float(data[context_end + h]))
    if (i + 1) % 50 == 0:
        print(f"  Chronos eval: {i + 1}/{len(test_data) - forecast_horizon + 1}", file=sys.stderr)

result = {
    "low": q[:, 0].numpy().tolist(),
    "median": q[:, 1].numpy().tolist(),
    "high": q[:, 2].numpy().tolist(),
    "test_preds": [p for p in preds],
    "test_actuals": [a for a in acts],
}
print(json.dumps(result))
"""

with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
    f.write(chronos_script)
    chronos_tmp = f.name

chronos_train_size = split_idx

try:
    result = subprocess.run(
        [sys.executable, chronos_tmp,
         json.dumps(data_raw.tolist()), str(CHRONOS_PRED_LEN),
         str(FORECAST_HORIZON), str(chronos_train_size)],
        capture_output=True, text=True, timeout=7200,
    )
    if result.stderr:
        print(result.stderr[-500:])
    if result.returncode != 0:
        print(f"  ERREUR Chronos: {result.stderr[:500]}")
        raise RuntimeError("Chronos subprocess failed")

    output_lines = result.stdout.strip().split("\n")
    chronos_data = json.loads(output_lines[-1])
    chronos_low = np.array(chronos_data["low"])
    chronos_median = np.array(chronos_data["median"])
    chronos_high = np.array(chronos_data["high"])
    chronos_test_preds = [np.array(p) for p in chronos_data["test_preds"]]
    chronos_test_actuals = [np.array(a) for a in chronos_data["test_actuals"]]
    chronos_ok = True
    print("  Chronos-3 OK.")
except Exception as e:
    print(f"  Chronos-3 echoue: {e}")
    chronos_ok = False
    chronos_test_preds = None
    chronos_test_actuals = None
finally:
    os.unlink(chronos_tmp)

dates_hist = ful_data["date"]
last_date = dates_hist.iloc[-1]
dates_forecast = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=CHRONOS_PRED_LEN, freq="W-MON")

# Tableau et figure Chronos par horizon
chronos_perf_rows = []
fig_chronos_hz = None

if chronos_ok and chronos_test_preds is not None:
    for h in range(FORECAST_HORIZON):
        yt = chronos_test_actuals[h]
        yp = chronos_test_preds[h]
        chronos_perf_rows.append({
            "Horizon": f"h={h+1}",
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE": float(mean_absolute_error(yt, yp)),
            "R2": float(r2_score(yt, yp)),
        })

    df_chronos_perf = pd.DataFrame(chronos_perf_rows).set_index("Horizon")

    # Figure Chronos multi-horizon
    fig_tmp, axes = plt.subplots(FORECAST_HORIZON, 1,
                                  figsize=(13, 3.5 * FORECAST_HORIZON), sharex=True)
    if FORECAST_HORIZON == 1:
        axes = [axes]
    for h in range(FORECAST_HORIZON):
        ax = axes[h]
        yt = chronos_test_actuals[h]
        yp = chronos_test_preds[h]
        mse_h = mean_squared_error(yt, yp)
        r2_h = r2_score(yt, yp)
        ax.plot(yt, label="Observe", color="#1f77b4")
        ax.plot(yp, label="Prediction Chronos-3", color="blue")
        ax.set_title(f"Chronos-3  -  h={h+1}  |  MSE={mse_h:.2f}  |  R2={r2_h:.3f}")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_chronos_hz = fig_to_base64(fig_tmp)

# ---------------------------------------------------------------------------
# 5. Figure comparative LSTM / Chronos-3
# ---------------------------------------------------------------------------
print("Figure comparative LSTM / Chronos...")

mask_2025 = (dates_hist >= "2025-01-01").values
dates_2025 = dates_hist[mask_2025].values
data_2025 = data_raw[mask_2025]

# LSTM de reference : predictions sur la zone test (> 2025-01-15)
y_test_h4, yhat_lstm_h4, _ = lstm_results[FORECAST_HORIZON]

test_start_idx = split_idx + FORECAST_HORIZON - 1
test_dates = dates_hist.iloc[test_start_idx:test_start_idx + len(y_test_h4)].values

yt_real = y_test_h4[:, FORECAST_HORIZON - 1]
lstm_pred = yhat_lstm_h4[:, FORECAST_HORIZON - 1]

fig, ax = plt.subplots(figsize=(15, 6))

# Historique recent
ax.plot(dates_2025, data_2025, color="gray", linewidth=1.2, label="Historique (2025)")

# Chronos prevision
if chronos_ok:
    ax.plot(dates_forecast, chronos_median, color="blue", linewidth=1.5, label="Chronos-3 (mediane)")
    ax.fill_between(dates_forecast, chronos_low, chronos_high, alpha=0.15, color="blue", label="Chronos IC 10%-90%")

# LSTM de reference sur la zone test
mask_test_2025 = test_dates > np.datetime64(SPLIT_DATE)
if mask_test_2025.any():
    ax.plot(test_dates[mask_test_2025], lstm_pred[mask_test_2025],
            color="green", linewidth=1.5, linestyle="-.",
            label=f"LSTM Post-COVID L={LSTM_REF_SEQ_LENGTH} (h={FORECAST_HORIZON})")
    ax.plot(test_dates[mask_test_2025], yt_real[mask_test_2025],
            color="black", linewidth=1, alpha=0.7, label="Observe (test)")

ax.set_title("Comparaison LSTM / Chronos-3 — Prevision grippe")
ax.set_xlabel("Date")
ax.set_ylabel("Incidence / 100 000 hab.")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_comparison = fig_to_base64(fig)

# Figure Chronos seul (zoom 2025-2027)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(dates_2025, data_2025, label="2025 (historique)", color="gray")
if chronos_ok:
    ax.plot(dates_forecast, chronos_median, label="Chronos-3 (mediane)", color="blue")
    ax.fill_between(dates_forecast, chronos_low, chronos_high, alpha=0.3, color="blue", label="IC 10%-90%")
ax.set_title("Chronos-3 — Prevision grippe (zoom 2025-2027)")
ax.set_xlabel("Date")
ax.set_ylabel("Incidence / 100 000 hab.")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig_chronos = fig_to_base64(fig)

# ---------------------------------------------------------------------------
# 6. Tableau recapitulatif global
# ---------------------------------------------------------------------------
print("Construction du tableau recapitulatif...")

all_metrics = pd.DataFrame(
    [m_naive, m_sarima, m_rf, m_lgbm],
    index=["Seasonal Naive", "SARIMA", "Random Forest", "LightGBM"]
)

for name, results in [("RNN", rnn_results), ("LSTM", lstm_results)]:
    y_test, yhat, _ = results[FORECAST_HORIZON]
    yt = y_test[:, FORECAST_HORIZON - 1] * data_std + data_mean
    yp = yhat[:, FORECAST_HORIZON - 1] * data_std + data_mean
    all_metrics.loc[name] = {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "R2": float(r2_score(yt, yp)),
        f"Coverage_{int((1 - ALPHA) * 100)}%": np.nan,
    }

if chronos_ok and chronos_test_preds is not None:
    h_idx = FORECAST_HORIZON - 1
    yt_c = chronos_test_actuals[h_idx]
    yp_c = chronos_test_preds[h_idx]
    all_metrics.loc["Chronos-3"] = {
        "RMSE": float(np.sqrt(mean_squared_error(yt_c, yp_c))),
        "MAE": float(mean_absolute_error(yt_c, yp_c)),
        "R2": float(r2_score(yt_c, yp_c)),
        f"Coverage_{int((1 - ALPHA) * 100)}%": np.nan,
    }

# ---------------------------------------------------------------------------
# 7. Generation du HTML
# ---------------------------------------------------------------------------
print("Generation du rapport HTML...")

chronos_section = ""
if chronos_ok:
    chronos_perf_html = ""
    chronos_hz_html = ""
    if chronos_perf_rows:
        chronos_perf_html = f"""
<h3>4.1 Performances Chronos-3 par horizon</h3>
{df_to_html(df_chronos_perf)}
"""
    if fig_chronos_hz:
        chronos_hz_html = f"""
<h3>4.2 Chronos-3 — Predictions par horizon</h3>
{img_tag(fig_chronos_hz)}
"""
    chronos_section = f"""
<div class="section">
<h2>4. Chronos-3 (modele pre-entraine)</h2>
<p>Amazon Chronos-3 (small) utilise en zero-shot sur toute la serie historique.
Evaluation glissante sur la partie test (20%) pour les horizons h=1 a h={FORECAST_HORIZON},
puis prevision future de {CHRONOS_PRED_LEN} semaines.</p>

{chronos_perf_html}
{chronos_hz_html}

<h3>4.3 Prevision future (zoom 2025-2027)</h3>
{img_tag(fig_chronos)}
</div>
"""
else:
    chronos_section = """
<div class="section">
<h2>4. Chronos-3 (modele pre-entraine)</h2>
<p><em>Chronos-3 n'a pas pu etre execute dans cet environnement.</em></p>
</div>
"""
lstm_benchmark_section = f"""
<div class="section">
<h2>3bis. Optimisation LSTM : impact de Seq_Length et de la periode d'entrainement</h2>
<p>Comparaison des performances du modele LSTM (horizon <b>H={FORECAST_HORIZON}</b>) pour differentes
longueurs de sequence (<code>{LSTM_SEQ_LENGTHS}</code>) sur deux jeux d'entrainement :
l'historique complet (1984-2025) et la periode post-COVID (a partir du {POST_COVID_DATE.strftime('%d/%m/%Y')}).
Tous les modeles sont evalues sur la meme periode de test (post-{SPLIT_DATE.strftime('%d/%m/%Y')}).</p>

<div class="highlight">
<b>Modele selectionne (critere : {SELECTION_METRIC}) :</b>
Dataset <b>{best_ds}</b> avec <code>seq_length = {best_seq}</code>
(RMSE = {best_lstm_cfg['RMSE']:.4f} | MAE = {best_lstm_cfg['MAE']:.4f} | R2 = {best_lstm_cfg['R2']:.4f}).
</div>

<h3>Tableau comparatif (trie par {SELECTION_METRIC})</h3>
{df_to_html(df_lstm_exp_sorted.set_index(["Dataset", "Seq_Length"]))}

<h3>Analyse visuelle et predictions du meilleur modele</h3>
{img_tag(fig_lstm_benchmark)}
</div>
"""

html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rapport — Prevision epidemie de grippe</title>
<style>
  body {{
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    max-width: 1100px;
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
    margin-top: 40px;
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
    font-size: 0.95em;
  }}
  .styled-table th {{
    background-color: #1a3a5c;
    color: white;
    padding: 10px 14px;
    text-align: center;
  }}
  .styled-table td {{
    padding: 8px 14px;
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
    padding: 20px 25px;
    margin: 20px 0;
    border-radius: 8px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
  }}
  .highlight {{
    background: #e8f0fe;
    padding: 12px 16px;
    border-radius: 6px;
    margin: 10px 0;
    font-style: italic;
  }}
  .side-by-side {{
    display: flex;
    gap: 20px;
  }}
  .side-by-side > div {{
    flex: 1;
  }}
  @media (max-width: 800px) {{
    .side-by-side {{
      flex-direction: column;
    }}
  }}
</style>
</head>
<body>

<h1>Prevision des epidemies de grippe en France</h1>
<p style="text-align:center; color:#666;">
  Projet Series Temporelles — M2 MAS SDSP<br>
  Donnees : Reseau Sentinelles (1984-2026) — Incidence pour 100 000 habitants
</p>

<div class="section">
<h2>1. Donnees</h2>
<p>Serie hebdomadaire de l'incidence du syndrome grippal en France metropolitaine,
issue du reseau Sentinelles ({len(ful_data)} semaines, de {ful_data["date"].iloc[0].strftime('%Y')} a {ful_data["date"].iloc[-1].strftime('%Y')}).</p>
{img_tag(fig_raw)}
</div>

<div class="section">
<h2>2. Modeles classiques</h2>
<p>Quatre modeles entraines sur 80% de la serie, evalues sur les 20% restants avec un horizon de <b>H={FORECAST_HORIZON} semaines</b>.</p>

<h3>2.1 Tableau de performances</h3>
{df_to_html(all_metrics)}

<h3>2.2 Predictions vs Observations</h3>
{img_tag(fig_classic)}
</div>

<div class="section">
<h2>3. Reseaux de neurones recurrents</h2>
<p>RNN entraine sur tout l'historique avec <code>seq_length={SEQ_LENGTH}</code> et LSTM de reference
entraine sur la periode post-COVID (a partir du {POST_COVID_DATE.strftime('%d/%m/%Y')}) avec
<code>seq_length={LSTM_REF_SEQ_LENGTH}</code>. Evaluation post-{SPLIT_DATE.strftime('%d/%m/%Y')}
pour les horizons h=1 a h={max(RNN_LSTM_HORIZONS)}.</p>

<div class="side-by-side">
<div>
<h3>3.1 Performances RNN par horizon</h3>
{df_to_html(df_rnn_perf)}
</div>
<div>
<h3>3.2 Performances LSTM par horizon</h3>
{df_to_html(df_lstm_perf)}
</div>
</div>

<h3>3.3 RNN — Predictions par horizon</h3>
{img_tag(fig_rnn_hz)}

<h3>3.4 LSTM — Predictions par horizon</h3>
{img_tag(fig_lstm_hz)}
</div>

{lstm_benchmark_section}

{chronos_section}

<div class="section">
<h2>5. Comparaison finale : LSTM / Chronos-3</h2>
<p>Superposition des predictions du modele LSTM de reference et de Chronos-3 sur la zone recente pour comparaison directe.</p>
{img_tag(fig_comparison)}

<div class="highlight">
Le modele LSTM de reference (entraine sur la periode post-COVID avec une fenetre de 52 semaines) est evalue
en mode test sur les donnees historiques, tandis que Chronos-3 genere des previsions futures au-dela de la serie observee.
La zone commune (2025) permet une comparaison visuelle directe.
</div>
</div>

<div class="section">
<h2>6. Synthese</h2>
{df_to_html(all_metrics)}
<p>Le modele <b>SARIMA</b> obtient les meilleures performances parmi les approches classiques
(meilleur R2, meilleure MAE). Les modeles RNN et LSTM montrent une degradation des performances
avec l'augmentation de l'horizon de prevision, ce qui est attendu.
Chronos-3 fournit des previsions probabilistes sans aucun re-entrainement.</p>
</div>

</body>
</html>"""

OUTPUT_HTML.write_text(html, encoding="utf-8")
print(f"\nRapport genere : {OUTPUT_HTML}")
