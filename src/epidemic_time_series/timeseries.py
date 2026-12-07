"""
timeseries.py : Bibliothèque unifiée pour le benchmarking de séries temporelles
avec prédiction ponctuelle et intervalles de prédiction.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor, plot_tree
from statsmodels.tsa.statespace.sarimax import SARIMAX


def plot_decision_tree(data, tree_to_plot, title=None):
    """Affiche un arbre de décision."""
    plt.figure(figsize=(20, 10))
    plot_tree(
        tree_to_plot,
        feature_names=data.columns.tolist(),
        filled=True,
        rounded=True,
        fontsize=12,
    )
    if title:
        plt.title(title)
    plt.show()


def evaluate_predictions(y_true, y_pred, lower=None, upper=None, label=""):
    """Calcule et affiche les métriques ponctuelles et d'intervalle."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    rsq = r2_score(y_true, y_pred)

    header = f"--- Évaluation {label} ---" if label else "--- Évaluation ---"
    print(header)
    print(f"RMSE : {rmse:.2f} | MAE : {mae:.2f} | R2 : {rsq:.3f}")

    if lower is not None and upper is not None:
        coverage = np.mean((y_true >= lower) & (y_true <= upper)) * 100
        width = np.mean(upper - lower)
        print(f"Intervalle -> Couverture : {coverage:.1f}% | Largeur moyenne : {width:.2f}")


class TimeSeriesModel:
    """Classe de base pour tous les modèles de séries temporelles (univariés ou tabulaires)."""

    def __init__(
        self,
        data: pd.DataFrame,
        target_name: str,
        train_size: float = 0.7,
        exclude_cols: list[str] | None = None,
    ):
        self.data = data.copy()
        self.target_name = target_name
        self.exclude_cols = exclude_cols or []

        self.train_size = (
            int(train_size * len(self.data)) if train_size < 1 else int(train_size)
        )

        self.model = None
        self.fitted = None
        self._prepare_splits()

    def _prepare_splits(self):
        """Sépare X et y en Train / Test sans mélanger l'ordre chronologique."""
        default_exclude = {col for col in self.data.columns if col.lower() in {"date", "week"}}
        cols_to_drop = list(default_exclude | set(self.exclude_cols) | {self.target_name})
        cols_to_drop = [c for c in cols_to_drop if c in self.data.columns]

        self.X = self.data.drop(columns=cols_to_drop)
        self.y = self.data[self.target_name]

        self.X_train = self.X.iloc[: self.train_size]
        self.y_train = self.y.iloc[: self.train_size]

        self.X_test = self.X.iloc[self.train_size :]
        self.y_test = self.y.iloc[self.train_size :]

    def create_lags(self, lags: list[int] = [1, 2, 3, 4, 52], rolling_windows: list[int] = [4, 12]):
        """Génère des variables retardées et moyennes glissantes (pour modèles tabulaires)."""
        df_feat = self.data.copy()
        for lag in lags:
            df_feat[f"lag_{lag}"] = df_feat[self.target_name].shift(lag)
        for window in rolling_windows:
            # shift(1) obligatoire pour éviter toute fuite de l'observation courante
            df_feat[f"rolling_mean_{window}"] = (
                df_feat[self.target_name].shift(1).rolling(window).mean()
            )

        self.data = df_feat.dropna().reset_index(drop=True)
        # Recalcul du split après suppression des NaN initiaux
        ratio = self.train_size / len(self.y)
        self.train_size = int(ratio * len(self.data))
        self._prepare_splits()
        return self

    def fit(self, **kwargs):
        raise NotImplementedError("La méthode fit() doit être implémentée dans la sous-classe.")

    def predict(self) -> np.ndarray:
        """Retourne les prédictions ponctuelles sur le jeu de test."""
        if self.fitted is None:
            raise RuntimeError("Le modèle doit être entraîné avec fit() avant predict().")
        return self.fitted.predict(self.X_test)

    def predict_interval(self, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retourne (y_pred, lower, upper) sur le jeu de test pour un niveau 1 - alpha."""
        raise NotImplementedError("predict_interval() n'est pas implémenté pour ce modèle.")

    def show_performance(self, alpha: float = 0.05):
        """Affiche les performances sur le jeu de test (ponctuel + intervalle si disponible)."""
        try:
            y_pred, lower, upper = self.predict_interval(alpha=alpha)
            evaluate_predictions(self.y_test, y_pred, lower, upper, label="Test")
        except NotImplementedError:
            y_pred = self.predict()
            evaluate_predictions(self.y_test, y_pred, label="Test")
    
    def plot_variables(
        self,
        columns: list[str] | str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        title: str | None = None,
    ):
        """_summary_

        Args:
            columns (list[str] | str | None, optional): _description_. Defaults to None.
            start_date (str | None, optional): _description_. Defaults to None.
            end_date (str | None, optional): _description_. Defaults to None.
            title (str | None, optional): _description_. Defaults to None.
        """
        # Par défaut, afficher la variable cible ; convertir str -> list[str]
        if columns is None:
            columns = [self.target_name]
        elif isinstance(columns, str):
            columns = [columns]

        df_plot = self.data.copy()

        # Détecter la colonne date si elle existe
        date_cols = [col for col in df_plot.columns if col.lower() == "date"]
        if date_cols:
            date_col = date_cols[0]
            df_plot[date_col] = pd.to_datetime(df_plot[date_col])
            if start_date:
                df_plot = df_plot[df_plot[date_col] >= pd.to_datetime(start_date)]
            if end_date:
                df_plot = df_plot[df_plot[date_col] <= pd.to_datetime(end_date)]
            x_axis = df_plot[date_col]
        else:
            x_axis = df_plot.index

        #Tracer chaque variable demandée
        plt.figure(figsize=(15, 5))
        for col in columns:
            if col not in df_plot.columns:
                print(f"Attention : la colonne '{col}' n'existe pas dans le DataFrame.")
                continue
            plt.plot(x_axis, df_plot[col], label=col, linewidth=1.2)

        plt.title(title or f"Évolution de {', '.join(columns)}")
        plt.xlabel("Date" if date_cols else "Index")
        plt.ylabel("Valeur")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


    def plot_predictions(self, alpha: float = 0.05, title: str | None = None):
        """Trace les vraies valeurs du jeu de test face aux prédictions et leur intervalle."""
        plt.figure(figsize=(15, 5))
        x_axis = self.y_test.index
        plt.plot(x_axis, self.y_test.values, label="Réel (Test)", color="black", linewidth=1.2)

        try:
            y_pred, lower, upper = self.predict_interval(alpha=alpha)
            plt.plot(x_axis, y_pred, label="Prédiction", color="tab:blue", linewidth=1.2)
            plt.fill_between(
                x_axis, lower, upper, color="tab:blue", alpha=0.2,
                label=f"Intervalle {int((1 - alpha) * 100)}%"
            )
        except NotImplementedError:
            y_pred = self.predict()
            plt.plot(x_axis, y_pred, label="Prédiction", color="tab:blue", linewidth=1.2)

        plt.title(title or f"Prédictions sur le jeu de test ({self.__class__.__name__})")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# ==============================================================================
# 1. MODÈLE NAÏF SAISONNIER (Baseline Niveau 0)
# ==============================================================================
class TimeSeriesSeasonalNaive(TimeSeriesModel):
    """Prédiction naïve saisonnière à 1 pas : y_hat(t) = y(t - season_length)."""

    def __init__(self, data: pd.DataFrame, target_name: str, train_size: float = 0.7, season_length: int = 52):
        super().__init__(data, target_name, train_size)
        self.season_length = season_length
        self.residuals_ = None

    def fit(self):
        # Résidus d'entraînement : y(t) - y(t - s)
        train_preds = self.y_train.shift(self.season_length)
        valid = train_preds.notna()
        self.residuals_ = (self.y_train[valid] - train_preds[valid]).values
        self.fitted = True
        return self

    def predict(self) -> np.ndarray:
        if self.fitted is None:
            raise RuntimeError("Appelez fit() avant predict().")
        # Décalage sur la série complète pour évaluer le 1-step-ahead sur la période de test
        full_preds = self.y.shift(self.season_length)
        return full_preds.iloc[self.train_size :].values

    def predict_interval(self, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_pred = self.predict()
        q_low, q_high = np.quantile(self.residuals_, [alpha / 2, 1 - alpha / 2])
        lower = np.maximum(0, y_pred + q_low)  # Incidence >= 0
        upper = y_pred + q_high
        return y_pred, lower, upper


# 2. MODÈLE SARIMA
class TimeSeriesSARIMA(TimeSeriesModel):
    """Modèle SARIMA univarié avec intervalle analytique (statsmodels)."""

    def fit(self, order: tuple = (1, 1, 1), seasonal_order: tuple = (1, 0, 1, 52)):
        self.model = SARIMAX(
            self.y_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fitted = self.model.fit(disp=False)
        return self.fitted

    def _get_test_prediction_obj(self):
        if self.fitted is None:
            raise RuntimeError("Appelez fit() avant predict().")
        # Applique les paramètres appris sur l'ensemble de la série pour obtenir le 1-step-ahead sur Test
        res_full = self.fitted.apply(self.y)
        return res_full.get_prediction(start=self.train_size, end=len(self.y) - 1)

    def predict(self) -> np.ndarray:
        return self._get_test_prediction_obj().predicted_mean.values

    def predict_interval(self, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pred_obj = self._get_test_prediction_obj()
        y_pred = pred_obj.predicted_mean.values
        conf_int = pred_obj.conf_int(alpha=alpha).values
        lower = np.maximum(0, conf_int[:, 0])
        upper = conf_int[:, 1]
        return y_pred, lower, upper

# 3. MODÈLES ARBRES : CART & RANDOM FOREST
class TimeSeriesDecisionTreeRegressor(TimeSeriesModel):
    """Modèle CART adapté aux séries temporelles (nécessite create_lags())."""

    def fit(self, random_state: int = 42, min_samples_leaf: int = 20):
        self.model = DecisionTreeRegressor(
            min_samples_leaf=min_samples_leaf, random_state=random_state
        )
        self.fitted = self.model.fit(self.X_train, self.y_train)
        return self.fitted


class TimeSeriesRandomForest(TimeSeriesModel):
    """Random Forest avec intervalles estimés par quantiles des arbres."""

    def fit(self, random_state: int = 42, n_estimators: int = 200, min_samples_leaf: int = 5):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        self.fitted = self.model.fit(self.X_train, self.y_train)
        return self.fitted

    def predict_interval(self, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.fitted is None:
            raise RuntimeError("Appelez fit() avant predict_interval().")
        # Prédictions individuelles de chaque arbre : shape (n_estimators, n_samples)
        all_tree_preds = np.array([tree.predict(self.X_test.values) for tree in self.fitted.estimators_])
        y_pred = np.mean(all_tree_preds, axis=0)
        lower = np.maximum(0, np.quantile(all_tree_preds, alpha / 2, axis=0))
        upper = np.quantile(all_tree_preds, 1 - alpha / 2, axis=0)
        return y_pred, lower, upper


# ==============================================================================
# 4. MODÈLE GRADIENT BOOSTING : LIGHTGBM QUANTILE (Baseline Niveau 2+)
# ==============================================================================
class TimeSeriesLGBM(TimeSeriesModel):
    """LightGBM entraînant 3 modèles : moyenne + bornes quantiles [alpha/2, 1-alpha/2]."""

    def fit(self, alpha: float = 0.05, random_state: int = 42, n_estimators: int = 200, learning_rate: float = 0.05):
        self.alpha_ = alpha
        params = dict(n_estimators=n_estimators, learning_rate=learning_rate, random_state=random_state, verbose=-1)

        self.model_mean = LGBMRegressor(objective="regression", **params).fit(self.X_train, self.y_train)
        self.model_low = LGBMRegressor(objective="quantile", alpha=alpha / 2, **params).fit(self.X_train, self.y_train)
        self.model_high = LGBMRegressor(objective="quantile", alpha=1 - alpha / 2, **params).fit(self.X_train, self.y_train)
        self.fitted = self.model_mean
        return self

    def predict(self) -> np.ndarray:
        if self.fitted is None:
            raise RuntimeError("Appelez fit() avant predict().")
        return self.model_mean.predict(self.X_test)

    def predict_interval(self, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_pred = self.predict()
        lower = np.maximum(0, self.model_low.predict(self.X_test))
        upper = self.model_high.predict(self.X_test)
        return y_pred, lower, upper


# Alias pour compatibilité avec votre code existant
TimesSeriesModel = TimeSeriesModel