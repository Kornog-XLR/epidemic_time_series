import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

SEQ_LENGTH = 4
FORECAST_HORIZON = 1
EPOCHS = 500

np.random.seed(1)
tf.random.set_seed(1)


df = pd.read_csv("data/incidence-sd-grippal.csv",index_col=[0])
df.dropna(inplace=True)
data = df["inc100"].to_list()


def build_data_seq(data, seq_length: int, forecast_horizon: int = 1):
    X = []
    y = []
    for t in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[t:t+seq_length])
        y.append(data[t+seq_length:t+seq_length+forecast_horizon])
    return X, y

X, y = build_data_seq(data, seq_length=SEQ_LENGTH, forecast_horizon=FORECAST_HORIZON)

# check
X = np.array(X).reshape(-1, SEQ_LENGTH, 1)
y = np.array(y)
print("X.shape", X.shape, "y.shape", y.shape)

# train test
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# model
def build_lstm_model(input_shape, forecast_horizon: int):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(forecast_horizon)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# # train du modèle sur 20 epochs
model = build_lstm_model((SEQ_LENGTH, X.shape[2]), FORECAST_HORIZON)
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

plt.plot(history.history["loss"], label="loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.legend()
plt.show()

# One-step forecast using true targets
yhat = model.predict(X_test)
yhat = yhat[:,0]

print("MSE", mean_squared_error(y_test, yhat))
print("R2", r2_score(y_test, yhat))

plt.plot(y_test, label="y")
plt.plot(yhat, label="yhat", color="green")
plt.title("LSTM Predictions")
plt.legend()
plt.show()

