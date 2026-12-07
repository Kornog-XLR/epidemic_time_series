import io
import requests
import pandas as pd

BASE = "https://www.sentiweb.fr/api/v1/datasets/rest"

def get_sentiweb(indicator=3, geo="PAY", source="rs", span="all"):
    """
    indicator : 3 = syndromes grippaux (voir /indicators pour les autres, ex. IRA)
    geo       : PAY (France métropolitaine), RDD (régions post-2016), REG (régions pré-2016)
    source    : 'rs' (Sentinelles seul, historique) ou 'rs_iqvia' (Sentinelles + IQVIA -> suffixe -ds2)
    span      : 'all' | 'short' (10 dernières semaines) | 'last'
    """
    ds_id = f"inc-{indicator}-{geo}" + ("-ds2" if source == "rs_iqvia" else "")
    r = requests.get(f"{BASE}/dataset",
                     params={"id": ds_id, "span": span},
                     headers={"Accept": "text/csv"}, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), comment="#", na_values=["-", ""])
    # semaine ISO YYYYWW -> date du lundi de la semaine
    df["date"] = pd.to_datetime(df["week"].astype(str) + "1", format="%G%V%u")
    return df.sort_values(["geo_insee", "date"]).reset_index(drop=True)

# (optionnel) liste des indicateurs/datasets disponibles
# ind = requests.get(f"{BASE}/indicators", timeout=60).json()

df = get_sentiweb(indicator=3, geo="PAY")

# --- Série temporelle hebdomadaire nationale ---
# ts = (df.set_index("date")["inc100"]          # incidence pour 100 000 hab.
#         .asfreq("W-MON"))                      # rend les semaines manquantes visibles (NaN)
# print(ts.isna().sum(), "semaines manquantes")
# print(ts.describe())

# # --- Exemple d'analyse : décomposition STL (saisonnalité annuelle ~52 semaines) ---
# from statsmodels.tsa.seasonal import STL
# import matplotlib.pyplot as plt

# ts_f = ts.interpolate(limit=4)                 # comble les petits trous seulement
# ts_f = ts_f.loc[ts_f.first_valid_index():ts_f.last_valid_index()]
# res = STL(ts_f, period=52, robust=True).fit()
# res.plot(); plt.tight_layout(); plt.show()

# # --- Pic épidémique par saison (saison = semaine 35 -> semaine 34) ---
# s = df.set_index("date")["inc100"]
# saison = (s.index - pd.Timedelta(weeks=34)).year
# pics = s.groupby(saison).agg(pic="max", semaine_pic="idxmax")
# print(pics.tail(10))

df = df[["inc100_low", "inc100", "inc100_up", "date", "week"]]
colonnes_a_imputer = ["inc100_low", "inc100", "inc100_up", "date", "week"]
df[colonnes_a_imputer] = df[colonnes_a_imputer].interpolate(method= "linear")
print(df)
df.to_csv("data/incidence-sd-grippal.csv", index=False)
