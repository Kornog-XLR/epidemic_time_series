import math

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX


class TimeSeriesModel:
    def __init__(
        self,
        data: pd.DataFrame,
        target_name: str = "inc100",
        train_size: float | int = 0.8,
        forecast_horizon: int = 1,
        exclude_cols: list[str] | None = None,
    ):
        if forecast_horizon < 1:
            raise ValueError("forecast_horizon doit être un entier >= 1.")

        self.data = data.copy().reset_index(drop=True)
        self.target_name = target_name
        self.forecast_horizon = forecast_horizon

        # Gestion de l'axe temporel pour les graphiques
        if "date" in self.data.columns:
            self.dates = pd.to_datetime(self.data["date"])
        else:
            self.dates = pd.Series(self.data.index, index=self.data.index)

        # Indice de coupure fixe AVANT tout dropna() pour aligner les 4 modèles
        if isinstance(train_size, float):
            self.split_idx = int(len(self.data) * train_size)
        else:
            self.split_idx = int(train_size)

        # Sécurisation contre la fuite de données contemporaines
        default_exclude = {"date", "week", "inc100_low", "inc100_up", target_name}
        if exclude_cols:
            default_exclude.update(exclude_cols)
        self.exclude_cols = list(default_exclude)

        self.y = self.data[self.target_name]
        self._prepare_splits()

    def _prepare_splits(self):
        feature_cols = [c for c in self.data.columns if c not in self.exclude_cols]
        self.X = self.data[feature_cols].copy()

        self.X_train = self.X.iloc[: self.split_idx]
        self.X_test = self.X.iloc[self.split_idx :]
        self.y_train = self.y.iloc[: self.split_idx]
        self.y_test = self.y.iloc[self.split_idx :]

    def create_lags(self, lags: list[int]):
        """Crée des lags décalés de (forecast_horizon - 1) sans désaligner y_test."""
        for lag in lags:
            effective_lag = lag + self.forecast_horizon - 1
            self.X[f"lag_{lag}"] = self.y.shift(effective_lag)

        valid_mask = self.X.notna().all(axis=1) & self.y.notna()
        X_valid = self.X.loc[valid_mask]
        y_valid = self.y.loc[valid_mask]

        # Découpage sur l'index d'origine : y_test reste strictement identique
        self.X_train = X_valid.loc[X_valid.index < self.split_idx]
        self.X_test = X_valid.loc[X_valid.index >= self.split_idx]
        self.y_train = y_valid.loc[y_valid.index < self.split_idx]
        self.y_test = y_valid.loc[y_valid.index >= self.split_idx]
        return self

    def evaluate(self, alpha: float = 0.05) -> dict:
        y_pred = self.predict()
        lower, upper = self.predict_interval(alpha=alpha)
        coverage = np.mean((self.y_test.values >= lower) & (self.y_test.values <= upper))
        return {
            "RMSE": float(np.sqrt(mean_squared_error(self.y_test, y_pred))),
            "MAE": float(mean_absolute_error(self.y_test, y_pred)),
            "R2": float(r2_score(self.y_test, y_pred)),
            f"Coverage_{int((1 - alpha) * 100)}%": float(coverage),
        }

    def plot_predictions(
        self,
        alpha: float = 0.05,
        n_train_tail: int = 52,
        ax: plt.Axes | None = None,
        title: str | None = None,
    ):
        y_pred = self.predict()
        lower, upper = self.predict_interval(alpha=alpha)

        train_tail = self.y_train.iloc[-n_train_tail:]
        x_train = self.dates.loc[train_tail.index]
        x_test = self.dates.loc[self.y_test.index]

        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(13, 5))

        ax.plot(
            x_train,
            train_tail.values,
            color="slategray",
            alpha=0.85,
            label=f"Train ({n_train_tail} dern. sem.)",
        )
        ax.axvline(x_test.iloc[0], color="black", linestyle="--", linewidth=1, label="Début Test")
        ax.plot(x_test, self.y_test.values, color="#1f77b4", linewidth=1.5, label="Observé (Test)")
        ax.plot(x_test, y_pred, color="#d62728", linewidth=1.5, label=f"Prédiction (H={self.forecast_horizon})")
        ax.fill_between(x_test, lower, upper, color="#d62728", alpha=0.2, label=f"IC {int((1 - alpha) * 100)}%")

        ax.set_title(title or f"{self.__class__.__name__} — Horizon {self.forecast_horizon} sem.")
        ax.set_ylabel(self.target_name)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

        if standalone:
            plt.tight_layout()
            plt.show()

    def show_performance(self, alpha: float = 0.05, n_train_tail: int = 52):
        metrics = self.evaluate(alpha=alpha)
        print(f"=== {self.__class__.__name__} (H={self.forecast_horizon} sem.) ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        self.plot_predictions(alpha=alpha, n_train_tail=n_train_tail)
        return metrics


class TimeSeriesSeasonalNaive(TimeSeriesModel):
    def __init__(
        self,
        data,
        target_name="inc100",
        train_size=0.8,
        forecast_horizon=1,
        season_length=52,
        exclude_cols=None,
    ):
        self.season_length = season_length
        super().__init__(data, target_name, train_size, forecast_horizon, exclude_cols)

    def fit(self):
        # Bloc 1 : Plus petit multiple de season_length >= forecast_horizon
        n_seasons = math.ceil(self.forecast_horizon / self.season_length)
        self.effective_shift_ = n_seasons * self.season_length

        if len(self.y_train) <= self.effective_shift_:
            raise ValueError("Historique d'entraînement insuffisant pour ce décalage saisonnier.")

        train_resid = self.y_train - self.y_train.shift(self.effective_shift_)
        self.resid_std_ = float(train_resid.dropna().std())
        return self

    def predict(self) -> np.ndarray:
        full_preds = self.y.shift(self.effective_shift_)
        return full_preds.loc[self.y_test.index].values

    def predict_interval(self, alpha: float = 0.05):
        z = norm.ppf(1 - alpha / 2)
        preds = self.predict()
        return preds - z * self.resid_std_, preds + z * self.resid_std_


class TimeSeriesSARIMA(TimeSeriesModel):
    def __init__(
        self,
        data,
        target_name="inc100",
        train_size=0.8,
        forecast_horizon=1,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 0, 52),
        exclude_cols=None,
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        super().__init__(data, target_name, train_size, forecast_horizon, exclude_cols)

    def fit(self):
        model = SARIMAX(
            self.y_train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fitted_ = model.fit(disp=False)
        self._forecast_cache = {}
        return self

    def _rolling_forecast(self, alpha: float = 0.05):
        # Mise en cache pour éviter de recalculer 4 fois la boucle lors de show_performance()
        if alpha in self._forecast_cache:
            return self._forecast_cache[alpha]

        preds, lowers, uppers = [], [], []
        # Bloc 2 : Prévision glissante à H pas sans fuite future
        for idx in self.y_test.index:
            cutoff = idx - self.forecast_horizon
            if cutoff < 0:
                raise ValueError(f"Index {idx} trop proche du début de la série pour H={self.forecast_horizon}.")

            hist = self.y.loc[:cutoff]
            res = self.fitted_.apply(hist)
            fc = res.get_forecast(steps=self.forecast_horizon)

            preds.append(float(fc.predicted_mean.iloc[-1]))
            conf = fc.conf_int(alpha=alpha).iloc[-1]
            lowers.append(float(conf.iloc[0]))
            uppers.append(float(conf.iloc[1]))

        result = (np.array(preds), np.array(lowers), np.array(uppers))
        self._forecast_cache[alpha] = result
        return result

    def predict(self) -> np.ndarray:
        preds, _, _ = self._rolling_forecast()
        return preds

    def predict_interval(self, alpha: float = 0.05):
        _, lowers, uppers = self._rolling_forecast(alpha=alpha)
        return lowers, uppers


class TimeSeriesRandomForest(TimeSeriesModel):
    def __init__(
        self,
        data,
        target_name="inc100",
        train_size=0.8,
        forecast_horizon=1,
        n_estimators=200,
        random_state=42,
        exclude_cols=None,
    ):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            oob_score=True,
            n_jobs=-1,
        )
        super().__init__(data, target_name, train_size, forecast_horizon, exclude_cols)

    def fit(self):
        if self.X_train.empty:
            raise ValueError("Aucune feature disponible. Appelez .create_lags(...) avant .fit().")
        self.model.fit(self.X_train, self.y_train)
        # Résidus Out-Of-Bag pour éviter le surapprentissage de l'intervalle sur le train
        self.abs_residuals_ = np.abs(self.y_train.values - self.model.oob_prediction_)
        return self

    def predict(self) -> np.ndarray:
        return self.model.predict(self.X_test)

    def predict_interval(self, alpha: float = 0.05):
        preds = self.predict()
        # Bloc 3 : Quantile empirique (1 - alpha) des erreurs absolues OOB
        q = float(np.quantile(self.abs_residuals_, 1 - alpha))
        return preds - q, preds + q


class TimeSeriesLGBM(TimeSeriesModel):
    def __init__(
        self,
        data,
        target_name="inc100",
        train_size=0.8,
        forecast_horizon=1,
        random_state=42,
        exclude_cols=None,
    ):
        self.random_state = random_state
        super().__init__(data, target_name, train_size, forecast_horizon, exclude_cols)

    def fit(self, alpha: float = 0.05):
        if self.X_train.empty:
            raise ValueError("Aucune feature disponible. Appelez .create_lags(...) avant .fit().")
        self.alpha_ = alpha
        params = {"random_state": self.random_state, "verbose": -1, "n_estimators": 200}

        self.model_mid = lgb.LGBMRegressor(objective="quantile", alpha=0.5, **params).fit(self.X_train, self.y_train)
        self.model_low = lgb.LGBMRegressor(objective="quantile", alpha=alpha / 2, **params).fit(self.X_train, self.y_train)
        self.model_high = lgb.LGBMRegressor(objective="quantile", alpha=1 - alpha / 2, **params).fit(self.X_train, self.y_train)
        return self

    def predict(self) -> np.ndarray:
        return self.model_mid.predict(self.X_test)

    def predict_interval(self, alpha: float | None = None):
        if alpha is not None and not np.isclose(alpha, self.alpha_):
            raise ValueError(f"Le modèle a été entraîné avec alpha={self.alpha_}. Ré-appelez .fit(alpha={alpha}).")
        return self.model_low.predict(self.X_test), self.model_high.predict(self.X_test)