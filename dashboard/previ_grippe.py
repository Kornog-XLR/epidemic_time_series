"""
previ_grippe.py - shared code for the PREVI-GRIPPE project.

The notebooks and the dashboard all import this single file, so that the published
evaluation and the weekly dashboard compute exactly the same quantities.
The file grows with the notebooks. Current content:
    1. Data access and preparation
    2. Epidemic threshold (Serfling periodic regression) and epidemic phases
    3. Forecasting models (Chronos-3, Timestral)
    4. From quantile forecasts to the probability of the epidemic phase
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import requests

# =============================================================================
# Constants
# =============================================================================
SENTIWEB_URL = "https://www.sentiweb.fr/api/v1/datasets/rest/dataset"

SEASON_START_WEEK = 35          # a season runs from ISO week 35 to ISO week 34 of the next year
SURVEILLANCE_FIRST_WEEK = 40    # influenza surveillance period of Sante publique France
SURVEILLANCE_LAST_WEEK = 15     # (S40 -> S15)
ONSET_FIRST_WEEK = 45           # an epidemic phase can only START between S45 and S15
                                # (why S45 and not S40: notebook 1, section 3.3)
COVID_SEASONS = (2020, 2021)    # seasons 2020-21 and 2021-22, influenza circulation disrupted

Q_LEVELS = np.round(np.r_[0.01, np.arange(0.05, 0.951, 0.05), 0.99], 2)   # 21 quantile levels
U_LEVELS = np.linspace(0.005, 0.995, 199)                                   # 199 trajectories

# INSEE codes of the 12 mainland continental regions (Corsica, code 94, is excluded)
REGIONS = {
    11: "Île-de-France",
    24: "Centre-Val de Loire",
    27: "Bourgogne-Franche-Comté",
    28: "Normandie",
    32: "Hauts-de-France",
    44: "Grand Est",
    52: "Pays de la Loire",
    53: "Bretagne",
    75: "Nouvelle-Aquitaine",
    76: "Occitanie",
    84: "Auvergne-Rhône-Alpes",
    93: "Provence-Alpes-Côte d'Azur",
}


# =============================================================================
# 1. Data access and preparation
# =============================================================================
def download_sentiweb(geo, csv_path, indicator=3):
    """Download a full weekly series from the Sentiweb API and save the file exactly as received.

    To be called ONCE A WEEK by the deployed dashboard, never by the notebooks, which read
    the saved files. indicator 3 = influenza-like illness (ILI); geo 'PAY' = mainland France,
    'RDD' = regions (post-2016 boundaries).
    """
    r = requests.get(
        SENTIWEB_URL,
        params={"id": f"inc-{indicator}-{geo}", "span": "all"},
        headers={"Accept": "text/csv"},
        timeout=120,
    )
    r.raise_for_status()
    Path(csv_path).write_bytes(r.content)


def load_sentinelles(csv_path):
    """Read a saved Sentiweb file. No network access."""
    return pd.read_csv(csv_path, comment="#", na_values=["-", ""])


def publication_date(csv_path):
    """Date and time at which Sentinelles published the data, read from the first line of the file."""
    with open(csv_path, encoding="latin-1") as f:
        return pd.Timestamp(json.loads(f.readline().lstrip("# "))["date"])


def season_of(dates):
    """Season of each date, labelled by its starting year (S35 of year y -> S34 of year y+1)."""
    iso = pd.DatetimeIndex(dates).isocalendar()
    year = iso["year"].to_numpy(dtype=int)
    week = iso["week"].to_numpy(dtype=int)
    return np.where(week >= SEASON_START_WEEK, year, year - 1)


def season_start(season):
    """Monday of ISO week 35 of the starting year of the season."""
    return pd.Timestamp(dt.date.fromisocalendar(int(season), SEASON_START_WEEK, 1))


def week_of_season(dates):
    """Rank of each week within its season (0 = ISO week 35)."""
    dates = pd.DatetimeIndex(dates)
    seasons = season_of(dates)
    starts = {s: season_start(s) for s in np.unique(seasons)}
    start = pd.DatetimeIndex([starts[s] for s in seasons])
    return np.asarray((dates - start).days // 7)


def in_surveillance_window(dates):
    """True for weeks S40 to S15, the influenza surveillance period."""
    week = pd.DatetimeIndex(dates).isocalendar()["week"].to_numpy(dtype=int)
    return (week >= SURVEILLANCE_FIRST_WEEK) | (week <= SURVEILLANCE_LAST_WEEK)


def standardize(raw, default_geo="FR"):
    """Tidy table on a regular weekly grid (Monday of each ISO week), one block per geography.

    Missing weeks are added and left as NaN, so that a shift of one row is always one week.
    """
    d = raw.copy()
    d["geo"] = d["geo_insee"] if "geo_insee" in d.columns else default_geo
    if "geo_name" not in d.columns:
        d["geo_name"] = d["geo"].astype(str)
    d["week"] = pd.to_numeric(d["week"]).round().astype(int)
    d = d.drop_duplicates(["geo", "week"])
    d["date"] = pd.to_datetime(d["week"].astype(str) + "1", format="%G%V%u")
    parts = []
    for g, x in d.groupby("geo", sort=True):
        x = x.set_index("date").sort_index()
        full = pd.date_range(x.index.min(), x.index.max(), freq="W-MON")
        x = x.reindex(full)
        x.index.name = "date"
        x["geo"] = g
        x["geo_name"] = x["geo_name"].ffill().bfill()
        parts.append(x.reset_index())
    d = pd.concat(parts, ignore_index=True)
    iso = d["date"].dt.isocalendar()
    d["iso_year"] = iso["year"].to_numpy(dtype=int)
    d["iso_week"] = iso["week"].to_numpy(dtype=int)
    d["week"] = d["iso_year"] * 100 + d["iso_week"]
    d["season"] = season_of(d["date"])
    d["wos"] = week_of_season(d["date"])
    for c in ["inc100", "inc100_low", "inc100_up"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    cols = ["geo", "geo_name", "date", "week", "iso_year", "iso_week", "season", "wos",
            "inc100", "inc100_low", "inc100_up"]
    return d[cols].reset_index(drop=True)


def data_quality(d, recent_from=2015):
    """Coverage, missing weeks and precision of the estimates, by geography.

    Precision is summarised by the relative width of the 95% confidence interval,
    (upper - lower) / incidence: the fewer the declaring GPs, the wider the interval.
    """
    d = d.assign(rel_ci=(d["inc100_up"] - d["inc100_low"]) / d["inc100"].where(d["inc100"] > 0))
    g = d.groupby("geo")
    out = pd.DataFrame({
        "name": g["geo_name"].first(),
        "first_week": g["date"].min(),
        "last_week": g["date"].max(),
        "n_weeks": g.size(),
        "n_missing": g["inc100"].apply(lambda s: int(s.isna().sum())),
    })
    rec = d[d["season"] >= recent_from]
    out[f"median_rel_ci_since_{recent_from}"] = rec.groupby("geo")["rel_ci"].median()
    winter = rec[in_surveillance_window(rec["date"])]
    out[f"median_rel_ci_winter_since_{recent_from}"] = winter.groupby("geo")["rel_ci"].median()
    return out


# =============================================================================
# 2. Epidemic threshold (Serfling) and epidemic phases
# =============================================================================
WEEKS_PER_YEAR = 365.25 / 7
_T0 = pd.Timestamp("1984-01-02")


def _design(dates, harmonics=2, trend=True):
    """Design matrix of the Serfling model: intercept, linear trend, yearly sine/cosine terms."""
    t = np.asarray((pd.DatetimeIndex(dates) - _T0).days, dtype=float) / 7.0
    cols = [np.ones_like(t), t] if trend else [np.ones_like(t)]
    for k in range(1, harmonics + 1):
        cols.append(np.cos(2 * np.pi * k * t / WEEKS_PER_YEAR))
        cols.append(np.sin(2 * np.pi * k * t / WEEKS_PER_YEAR))
    return np.column_stack(cols)


def onset_allowed(dates, first_week=ONSET_FIRST_WEEK):
    """True for the weeks in which an epidemic phase may start (first_week to S15)."""
    week = pd.DatetimeIndex(dates).isocalendar()["week"].to_numpy(dtype=int)
    return (week >= first_week) | (week <= SURVEILLANCE_LAST_WEEK)


def training_seasons(available, target_season, n_seasons=10, exclude=COVID_SEASONS):
    """The n most recent seasons before the target season, COVID seasons excluded."""
    cands = sorted((int(s) for s in available if s < target_season and s not in exclude), reverse=True)
    return sorted(cands[:n_seasons])


def fit_serfling(geo_df, target_season, n_seasons=10, exclude_pct=85, level=0.90,
                 harmonics=2, min_seasons=5, min_weeks_per_season=40,
                 first_train_season=None, trend=True):
    """Epidemic threshold of one season, from data of previous seasons only.

    Steps (see notebook for the plain-language explanation):
      1. keep the n_seasons most recent complete seasons before the target season (COVID excluded);
      2. remove the weeks above the exclude_pct percentile (epidemic weeks would inflate the baseline);
      3. fit by least squares: incidence = a + b*t + sum_k [c_k cos(2 pi k t / 52.18) + d_k sin(...)];
      4. threshold = upper limit of the two-sided `level` prediction interval (90% as Sentinelles).

    Returns one row per week of the target season (all 52-53 weeks, including weeks not yet
    observed) with the baseline and the threshold, or None if the history is too short.

    first_train_season and trend=False are used only in a sensitivity analysis (threshold learned
    on recent seasons only, too few to estimate a trend).
    """
    past = geo_df[geo_df["season"] < target_season]
    counts = past.groupby("season")["inc100"].count()
    available = counts[counts >= min_weeks_per_season].index
    if first_train_season is not None:
        available = available[available >= first_train_season]
    train = training_seasons(available, target_season, n_seasons)
    if len(train) < min_seasons:
        return None
    tr = past[past["season"].isin(train)].dropna(subset=["inc100"])
    cut = float(np.percentile(tr["inc100"], exclude_pct))
    tr = tr[tr["inc100"] <= cut]
    X = _design(tr["date"], harmonics, trend)
    y = tr["inc100"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / (len(y) - X.shape[1])
    xtx_inv = np.linalg.inv(X.T @ X)
    dates = pd.date_range(season_start(target_season),
                          season_start(target_season + 1) - pd.Timedelta(weeks=1), freq="W-MON")
    X0 = _design(dates, harmonics, trend)
    base = X0 @ beta
    se = np.sqrt(s2 * (1.0 + np.einsum("ij,jk,ik->i", X0, xtx_inv, X0)))
    z = NormalDist().inv_cdf(0.5 + level / 2)
    return pd.DataFrame({
        "date": dates,
        "season": target_season,
        "baseline": base,
        "threshold": base + z * se,
        "n_train_seasons": len(train),
        "train_seasons": ",".join(map(str, train)),
        "exclusion_cut": cut,
    })


def phase_paths(above, allowed):
    """Apply the Sentinelles rule to one or several series of weeks.

    above   : bool array (n_series, n_weeks), True when incidence is above the threshold
    allowed : bool array (n_weeks,), True when an epidemic phase may start (S45 -> S15)

    The epidemic phase STARTS at the first of two consecutive weeks above the threshold
    and ENDS at the first of two consecutive weeks below it. The last week of a series
    cannot be confirmed (the rule needs the following week) and keeps the current state.
    """
    above = np.atleast_2d(np.asarray(above, dtype=bool))
    allowed = np.asarray(allowed, dtype=bool)
    n, n_weeks = above.shape
    state = np.zeros(n, dtype=bool)
    out = np.zeros((n, n_weeks), dtype=bool)
    for i in range(n_weeks):
        if i + 1 < n_weeks:
            start = ~state & allowed[i] & above[:, i] & above[:, i + 1]
            stop = state & ~above[:, i] & ~above[:, i + 1]
            state = (state | start) & ~stop
        out[:, i] = state
    return out


def epidemic_phases(geo_df, seasons, first_week=ONSET_FIRST_WEEK, **serfling_kw):
    """Thresholds and observed epidemic phases, season by season, for one geography.

    Each season's threshold uses only earlier seasons, so it would have been available
    in real time at the start of that season.
    """
    thr = [fit_serfling(geo_df, s, **serfling_kw) for s in seasons]
    thr = [t for t in thr if t is not None]
    if not thr:
        return pd.DataFrame(), pd.DataFrame()
    thr = pd.concat(thr, ignore_index=True)
    d = geo_df.merge(thr.drop(columns="season"), on="date", how="inner").sort_values("date")
    parts = []
    for _, x in d.groupby("season"):
        above = (x["inc100"] > x["threshold"]).to_numpy()
        phase = phase_paths(above[None, :], onset_allowed(x["date"], first_week))[0]
        parts.append(x.assign(above=above, epidemic=phase))
    return thr, pd.concat(parts, ignore_index=True)


def season_summary(ph):
    """One row per season: onset, end, duration, peak and delay from onset to peak."""
    rows = []
    for s, x in ph.groupby("season"):
        x = x.dropna(subset=["inc100"])
        if x.empty:
            continue
        epi = x[x["epidemic"]]
        pk = x.loc[x["inc100"].idxmax()]
        onset = epi["date"].min() if len(epi) else pd.NaT
        end = epi["date"].max() if len(epi) else pd.NaT
        rows.append({
            "season": int(s),
            "label": f"{int(s)}-{str(int(s) + 1)[-2:]}",
            "onset": onset,
            "onset_iso_week": int(epi["iso_week"].iloc[0]) if len(epi) else np.nan,
            "onset_wos": int(epi["wos"].iloc[0]) if len(epi) else np.nan,
            "last_epidemic_week": end,
            "duration_weeks": int(len(epi)),
            "peak_date": pk["date"],
            "peak_iso_week": int(pk["iso_week"]),
            "peak_wos": int(pk["wos"]),
            "peak_incidence": float(pk["inc100"]),
            "onset_to_peak_weeks": (pk["date"] - onset).days // 7 if pd.notna(onset) else np.nan,
            "n_train_seasons": int(x["n_train_seasons"].iloc[0]),
        })
    return pd.DataFrame(rows).set_index("season")


# =============================================================================
# 3. Forecasting models
# =============================================================================
def make_context(geo_df, t):
    """History available at week t (included); internal gaps interpolated linearly.

    geo_df must be indexed by date. Same treatment for every model.
    """
    ctx = geo_df.loc[:t, "inc100"].interpolate(limit_area="inside").dropna()
    return ctx.to_numpy(dtype=np.float32)


class Chronos3Model:
    """Chronos-3 large (Amazon, 1.5 billion parameters), zero-shot.

    Training data cut-off: 15 January 2025.
    """
    name = "chronos-3-large"
    model_id = "amazon/chronos-3-large"
    revision = "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"      # exact version of the weights, fixed for the study
    packages = ("chronos-forecasting", "torch")

    def __init__(self, device="cpu"):
        from chronos import Chronos3Pipeline
        from huggingface_hub import snapshot_download
        path = snapshot_download(self.model_id, revision=self.revision)
        self.pipe = Chronos3Pipeline.from_pretrained(path, device_map=device)

    def predict(self, context, horizon):
        quantiles, _ = self.pipe.predict_quantiles(
            [context], prediction_length=horizon, quantile_levels=[float(q) for q in Q_LEVELS])
        return np.sort(quantiles[0][0].float().cpu().numpy().astype(float), axis=1)      # (horizon, 21)


class TimestralModel:
    """Timestral 209M (Mistral AI), zero-shot. Training data cut-off not published."""
    name = "timestral-209m"
    model_id = "mistralai/Timestral-209M"
    revision = "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"      # exact version of the weights, fixed for the study
    packages = ("timestral", "torch")

    def __init__(self, device="cpu"):
        from huggingface_hub import snapshot_download
        from timestral import TimestralForecaster
        path = snapshot_download(self.model_id, revision=self.revision)
        self.model = TimestralForecaster.from_pretrained(path, device=device)

    def predict(self, context, horizon):
        fc = self.model.forecast(context, prediction_length=horizon)
        q = [np.asarray(fc.quantile(float(level)), dtype=float).reshape(-1) for level in Q_LEVELS]
        return np.sort(np.stack(q, axis=1), axis=1)                                      # (horizon, 21)


# =============================================================================
# 4. From quantile forecasts to the probability of the epidemic phase
# =============================================================================
def trajectories(q):
    """(K weeks, 21 quantiles) -> (199, K): trajectory j follows quantile level U_LEVELS[j] at every week."""
    if q.shape[0] == 0:
        return np.empty((len(U_LEVELS), 0))
    return np.stack([np.interp(U_LEVELS, Q_LEVELS, np.sort(q[k])) for k in range(q.shape[0])], axis=1)


def prob_epidemic(q, t, h, geo_df, threshold):
    """Probability that week t+h belongs to the epidemic phase, from a forecast made at week t.

    For each of the 199 trajectories, the observed weeks of the season (up to t) are followed
    by the simulated weeks; the Sentinelles rule is applied exactly as for the observed data;
    the probability is the share of trajectories in which week t+h is epidemic.

    q        : quantile forecast (K, 21) for weeks t+1 ... t+K (K >= h+1)
    geo_df   : observed data, indexed by date (column inc100)
    threshold: Series of the epidemic threshold indexed by date (all weeks of the season)
    """
    target = t + pd.Timedelta(weeks=h)
    s = int(season_of([target])[0])
    dates = pd.date_range(season_start(s), target + pd.Timedelta(weeks=1), freq="W-MON")
    th = threshold.reindex(dates).to_numpy(dtype=float)
    if np.isnan(th).any():
        return np.nan
    steps = np.asarray((dates - t).days // 7)          # <= 0: observed, >= 1: simulated
    if steps.max() > q.shape[0]:
        raise ValueError("forecast horizon too short for this target")
    paths = trajectories(q)
    obs = geo_df["inc100"].reindex(dates).to_numpy(dtype=float)
    values = np.where(steps[None, :] <= 0, obs[None, :], paths[:, np.clip(steps - 1, 0, q.shape[0] - 1)])
    with np.errstate(invalid="ignore"):
        above = values > th[None, :]
    phase = phase_paths(above, onset_allowed(dates))
    return float(phase[:, -2].mean())
