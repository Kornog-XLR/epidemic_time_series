import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from chronos import Chronos3Pipeline

pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")

df = pd.read_csv("data/incidence-sd-grippal.csv", index_col=[0])
df.dropna(inplace=True)
data = np.array(df["inc100"].to_list())

PREDICTION_LENGTH = 52

context = torch.tensor(data, dtype=torch.float32).reshape(1, 1, -1)
quantiles, mean = pipe.predict_quantiles(context, prediction_length=PREDICTION_LENGTH, quantile_levels=[0.1, 0.5, 0.9])

q = quantiles[0][0]  # shape: (prediction_length, n_quantiles)
low = q[:, 0].numpy()
median = q[:, 1].numpy()
high = q[:, 2].numpy()

# Build date index for historical + forecast
dates_hist = pd.to_datetime(df["date"])
last_date = dates_hist.iloc[-1]
dates_forecast = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=PREDICTION_LENGTH, freq="W-MON")

# Zoom: 2025 (historique) + 2027 (prédiction)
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

