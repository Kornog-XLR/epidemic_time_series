import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline
from sklearn.metrics import mean_squared_error, r2_score

pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")

df = pd.read_csv("data/incidence-sd-grippal.csv", index_col=[0])
df.dropna(inplace=True)
data = np.array(df["inc100"].to_list())

FORECAST_HORIZON = 4
CUTOFF_DATE = pd.Timestamp("2025-01-15")  # Date de fin d'entrainement de Chronos-3

# --- Evaluation sur la partie test (meme split 80/20 que RNN/LSTM) ---
train_size = int(len(data) * 0.8)
test_data = data[train_size:]

# Prevision glissante : on predit H pas, et on stocke chaque horizon
# predictions[h] = liste des predictions a horizon h+1
predictions = [[] for _ in range(FORECAST_HORIZON)]
actuals = [[] for _ in range(FORECAST_HORIZON)]

for i in range(len(test_data) - FORECAST_HORIZON + 1):
    context_end = train_size + i
    context = torch.tensor(data[:context_end], dtype=torch.float32).reshape(1, 1, -1)
    with torch.no_grad():
        quantiles, _ = pipe.predict_quantiles(
            context, prediction_length=FORECAST_HORIZON, quantile_levels=[0.1, 0.5, 0.9]
        )
    q = quantiles[0][0]
    median_pred = q[:, 1].numpy()
    for h in range(FORECAST_HORIZON):
        predictions[h].append(median_pred[h])
        actuals[h].append(data[context_end + h])

    if (i + 1) % 50 == 0:
        print(f"  {i + 1}/{len(test_data) - FORECAST_HORIZON + 1}")

predictions = [np.array(p) for p in predictions]
actuals = [np.array(a) for a in actuals]

# --- Metriques par horizon ---
print(f"\n=== Chronos-3 — Performances par horizon ===")
for h in range(FORECAST_HORIZON):
    mse_h = mean_squared_error(actuals[h], predictions[h])
    r2_h = r2_score(actuals[h], predictions[h])
    print(f"  h={h+1}  —  MSE={mse_h:.2f}  |  R²={r2_h:.3f}")

# --- Figure : predictions vs observations par horizon (comme RNN/LSTM) ---
fig, axes = plt.subplots(FORECAST_HORIZON, 1, figsize=(12, 3 * FORECAST_HORIZON), sharex=True)
for h in range(FORECAST_HORIZON):
    ax = axes[h]
    mse_h = mean_squared_error(actuals[h], predictions[h])
    r2_h = r2_score(actuals[h], predictions[h])
    ax.plot(actuals[h], label="y", color="#1f77b4")
    ax.plot(predictions[h], label="yhat", color="blue")
    ax.set_title(f"h={h+1}  —  MSE={mse_h:.2f}  |  R²={r2_h:.3f}")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Figure : zoom 2025 + prévision future (52 semaines) ---
PREDICTION_LENGTH = 52

context = torch.tensor(data, dtype=torch.float32).reshape(1, 1, -1)
with torch.no_grad():
    quantiles, mean = pipe.predict_quantiles(
        context, prediction_length=PREDICTION_LENGTH, quantile_levels=[0.1, 0.5, 0.9]
    )

q = quantiles[0][0]
low = q[:, 0].numpy()
median = q[:, 1].numpy()
high = q[:, 2].numpy()

dates_hist = pd.to_datetime(df["date"])
last_date = dates_hist.iloc[-1]
dates_forecast = pd.date_range(
    start=last_date + pd.Timedelta(weeks=1), periods=PREDICTION_LENGTH, freq="W-MON"
)

mask_2025 = (dates_hist >= "2025-01-01").values
dates_2025 = dates_hist[mask_2025].values
data_2025 = data[mask_2025]

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(dates_2025, data_2025, label="2025 (historique)", color="gray")
ax.plot(dates_forecast, median, label="2027 (prédiction)", color="blue")
ax.fill_between(dates_forecast, low, high, alpha=0.3, color="blue", label="Intervalle 10%-90%")
ax.set_title("Chronos-3 — Prévision grippe (zoom 2025-2027)")
ax.set_xlabel("Date")
ax.set_ylabel("Incidence pour 100 000 hab.")
ax.legend()
plt.tight_layout()
plt.show()
