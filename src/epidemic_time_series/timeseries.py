"""
The aim of timeseries.py is to provide a simple library to avoid repetitive code.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor, plot_tree


def plot_decision_tree(data, tree_to_plot, title) :
    """Display the decision tree of the Random Forest

    Args:
        data (_type_): _description_
        tree_to_plot (_type_): _description_
        title (_type_): _description_
    """
    plt.figure(figsize=(20,10))
    plot_tree(tree_to_plot, feature_names=data.columns.tolist(), filled=True, rounded=True, fontsize=12)
    if title :
        plt.title(title)
    plt.show()

def _show_performance(y_true, y_pred) :
    """_summary_

    Args:
        y_true (_type_): _description_
        y_pred (_type_): _description_
    """
    mse = mean_squared_error(y_true, y_pred)
    rsq = r2_score(y_true, y_pred)
    
    print("Évaluation MSE : ", mse)
    print("Évaluation R2 : ", rsq)


class TimesSeriesModel:
    """_summary_
    """
    def __init__(self, data: pd.DataFrame, target_name: str, train_size: float = 0.7):
        """_summary_

        Args:
            data (pd.DataFrame): _description_
            target_name (str): _description_
            train_size (float, optional): _description_. Defaults to 0.7.
        """
        self.data = data.copy()
        self.target_name = target_name

        if train_size < 1:
            self.train_size = int(train_size * len(self.data))
        else:
            self.train_size = int(train_size)

        # Exclusion insensible à la casse pour la colonne date
        cols_to_exclude = [
            col for col in self.data.columns
            if col.lower() == "date" or col == target_name
        ]
        self.X = self.data.drop(columns=cols_to_exclude)
        self.y = self.data[target_name]

        self.X_train = self.X.iloc[:self.train_size]
        self.y_train = self.y.iloc[:self.train_size]

        self.X_test = self.X.iloc[self.train_size:]
        self.y_test = self.y.iloc[self.train_size:]

        self.model = None
        self.fitted = None

    def show_performance(self):
        """_summary_
        """
        if self.fitted is None:
            print("this model is not fitted.")
            return

        _show_performance(self.y_train, self.fitted.predict(self.X_train))
        _show_performance(self.y_test, self.fitted.predict(self.X_test))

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

class TimeSeriesRandomForest(TimesSeriesModel):
    """Modèle Random Forest adapté aux séries temporelles."""

    def fit(self, random_state: int = 42, n_estimators: int = 200):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state
        )
        self.fitted = self.model.fit(X=self.X_train, y=self.y_train)
        return self.fitted


class TimeSeriesDecisionTreeRegressor(TimesSeriesModel):
    """Modèle CART (DecisionTreeRegressor) adapté aux séries temporelles."""

    def fit(self, random_state: int = 42, min_samples_leaf: int = 100):
        self.model = DecisionTreeRegressor(
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )
        self.fitted = self.model.fit(X=self.X_train, y=self.y_train)
        return self.fitted