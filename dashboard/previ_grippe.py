"""
previ_grippe.py - shared code for the PREVI-GRIPPE project.

The notebooks and the dashboard all import this single file, so that the published
evaluation and the weekly dashboard compute exactly the same quantities.
The file grows with the notebooks. Current content:
    1. Data access and preparation
    2. Epidemic threshold (Serfling periodic regression) and epidemic phases
    3. Forecasting models (Chronos-3, Timestral, SARIMA) and week-by-week replay
    4. From quantile forecasts to the probability of the epidemic phase
    5. Historical frequency (main comparator)
    6. Scores
    7. Spatial autocorrelation between regions (Moran's I)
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


def iso_label(season, wos):
    """ISO week (e.g. 'S53') of a given rank in a given season; correct for 53-week years."""
    return f"S{(season_start(season) + pd.Timedelta(weeks=int(wos))).isocalendar()[1]:02d}"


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


class SarimaModel:
    """SARIMA (1,0,1)(1,0,0)52 with a constant, on log(incidence + 1): classical comparator.

    Parameters are estimated once on `train` (history before the evaluated seasons) and then
    frozen; at each origin the model is updated with the new observations, not re-estimated.
    seasonal_order and trend are changed only in a sensitivity analysis.
    """
    name = "sarima"

    def __init__(self, train, seasonal_order=(1, 0, 0, 52), trend="c"):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        self.fit = SARIMAX(np.log1p(np.asarray(train, dtype=float)), order=(1, 0, 1),
                           seasonal_order=seasonal_order, trend=trend).fit(disp=False)

    def predict(self, context, horizon):
        fc = self.fit.apply(np.log1p(np.asarray(context, dtype=float))).get_forecast(horizon)
        z = np.array([NormalDist().inv_cdf(float(level)) for level in Q_LEVELS])
        q = np.expm1(fc.predicted_mean[:, None] + fc.se_mean[:, None] * z[None, :])
        return np.sort(np.clip(q, 0, None), axis=1)                                      # (horizon, 21)


def replay(load_model, geo_df, origins, cache_path, horizon=16):
    """Forecasts issued at each origin, using only the data up to that week.

    geo_df must be indexed by date. Forecasts are saved in cache_path (CSV): only the missing
    origins are computed, and the model is loaded (load_model()) only if there are some.
    Returns a dict origin -> quantiles (horizon, 21).
    """
    cache_path = Path(cache_path)
    cols = [f"q{level:.2f}" for level in Q_LEVELS]
    saved = pd.read_csv(cache_path, parse_dates=["origin"]) if cache_path.exists() else pd.DataFrame(columns=["origin"])
    todo = [t for t in origins if t not in set(saved["origin"])]
    if todo:
        model = load_model()
        new = []
        for t in todo:
            q = pd.DataFrame(model.predict(make_context(geo_df, t), horizon), columns=cols).round(2)
            q.insert(0, "h", range(1, horizon + 1))
            q.insert(0, "origin", t)
            new.append(q)
        saved = pd.concat([x for x in [saved, *new] if len(x)], ignore_index=True).sort_values(["origin", "h"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        saved.to_csv(cache_path, index=False, lineterminator=chr(10))
    return {t: x.sort_values("h")[cols].to_numpy(dtype=float) for t, x in saved.groupby("origin") if t in set(origins)}


# =============================================================================
# 4. From quantile forecasts to the probability of the epidemic phase
# =============================================================================
def trajectories(q):
    """(K weeks, 21 quantiles) -> (199, K): trajectory j follows quantile level U_LEVELS[j] at every week."""
    if q.shape[0] == 0:
        return np.empty((len(U_LEVELS), 0))
    return np.stack([np.interp(U_LEVELS, Q_LEVELS, np.sort(q[k])) for k in range(q.shape[0])], axis=1)


def prob_epidemic(q, t, h, geo_df, threshold, first_week=ONSET_FIRST_WEEK):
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
    phase = phase_paths(above, onset_allowed(dates, first_week))
    return float(phase[:, -2].mean())


def truth_series(ph, last_date):
    """Observed epidemic phase by date (1/0), NaN when not confirmable yet (last observed week)."""
    s = ph.set_index("date")["epidemic"].astype(float)
    s[s.index >= last_date] = np.nan
    return s


def peak_forecast(q, t, geo_df):
    """Predicted date and height of the season peak (medians over the 199 trajectories).

    The observed part of the season (up to t) is followed by the simulated weeks of the
    same season; the peak of each trajectory is its maximum.
    """
    s = int(season_of([t + pd.Timedelta(weeks=1)])[0])
    fut = pd.date_range(t + pd.Timedelta(weeks=1), periods=q.shape[0], freq="W-MON")
    keep = season_of(fut) == s
    paths = trajectories(q[keep])
    fut = fut[keep]
    obs = geo_df.loc[(geo_df.index >= season_start(s)) & (geo_df.index <= t), "inc100"].dropna()
    obs_max = obs.max() if len(obs) else -np.inf
    obs_date = obs.idxmax() if len(obs) else None
    if paths.shape[1] == 0:
        return obs_date, obs_max
    fut_max = paths.max(axis=1)
    idx = paths.argmax(axis=1)
    dates = [fut[i] if m > obs_max else obs_date for i, m in zip(idx, fut_max)]
    dates = sorted(d for d in dates if d is not None)
    heights = np.maximum(fut_max, obs_max)
    return (dates[len(dates) // 2] if dates else None), float(np.median(heights))


# =============================================================================
# 5. Historical frequency (main comparator)
# =============================================================================
def historical_frequency(ph, target_date, n_seasons=10, issued=None):
    """Share of the n previous seasons (COVID seasons excluded) in which the same week was epidemic.

    ph: observed epidemic phases (epidemic_phases). Weeks are matched by their rank in the season.
    issued (sensitivity analysis): date of issue of a forecast made before the onset. Only the past
    seasons whose epidemic had not started either at that point of the season are then counted.
    """
    season = int(season_of([target_date])[0])
    wos = int(week_of_season([target_date])[0])
    past = training_seasons(ph["season"].unique(), season, n_seasons)
    if issued is not None:
        started = ph[ph["epidemic"] & (ph["wos"] <= int(week_of_season([issued])[0]))]["season"].unique()
        past = [s for s in past if s not in started]
    x = ph[ph["season"].isin(past) & (ph["wos"] == wos)]
    return float(x["epidemic"].mean())


def historical_curve(geo_df, dates, n_seasons=10, first_season=None):
    """Same idea for the incidence curve: median incidence of the same week over the n previous seasons.

    geo_df needs the columns season, wos and inc100. first_season: ignore earlier seasons.
    """
    available = [s for s in geo_df["season"].unique() if first_season is None or s >= first_season]
    out = []
    for date, season, wos in zip(dates, season_of(dates), week_of_season(dates)):
        past = training_seasons(available, season, n_seasons)
        out.append(geo_df.loc[geo_df["season"].isin(past) & (geo_df["wos"] == wos), "inc100"].median())
    return np.array(out, dtype=float)


# =============================================================================
# 6. Scores
# =============================================================================
def brier(p, y):
    """Mean squared difference between the announced probability and the outcome (0/1)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))


def brier_skill(p, p_ref, y):
    """1 - Brier(model) / Brier(reference). Positive = better than the reference."""
    b_ref = brier(p_ref, y)
    return 1.0 - brier(p, y) / b_ref if b_ref > 0 else np.nan


def bootstrap_bss(df, col, ref_col, y_col="y", cluster_col="cluster", n_boot=2000, block=4, seed=2026):
    """95% interval of the Brier skill score.

    Successive weeks are not independent. With at least 5 clusters (region-seasons), whole
    clusters are resampled; otherwise, blocks of `block` consecutive weeks are resampled.
    """
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    p, pr, y = (df[c].to_numpy(dtype=float) for c in (col, ref_col, y_col))
    clusters = df[cluster_col].to_numpy()
    uniq = pd.unique(clusters)
    vals = []
    if len(uniq) >= 5:
        groups = [np.flatnonzero(clusters == c) for c in uniq]
        for _ in range(n_boot):
            pick = rng.integers(0, len(groups), size=len(groups))
            i = np.concatenate([groups[k] for k in pick])
            vals.append(brier_skill(p[i], pr[i], y[i]))
    else:
        n = len(y)
        b = max(1, min(block, n))
        for _ in range(n_boot):
            starts = rng.integers(0, n - b + 1, size=int(np.ceil(n / b)))
            i = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
            vals.append(brier_skill(p[i], pr[i], y[i]))
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if len(vals) else (np.nan, np.nan)


def bootstrap_bss_regions(df, col, ref_col, y_col="y", n_boot=2000, block=4, seed=2026):
    """95% interval of the Brier skill score when several regions are pooled.

    Regions follow the same national wave, so they are kept together: blocks of consecutive
    weeks of issue, common to all regions, are resampled within each season (circular blocks,
    so that the first and last weeks are drawn as often as the others).
    df needs the columns season and origin. The interval is valid for the seasons studied only.
    """
    rng = np.random.default_rng(seed)
    err = pd.DataFrame({"season": df["season"], "origin": df["origin"],
                        "model": (df[col] - df[y_col]) ** 2, "ref": (df[ref_col] - df[y_col]) ** 2})
    weekly = err.groupby(["season", "origin"])[["model", "ref"]].sum()
    total = np.zeros((n_boot, 2))
    for _, x in weekly.groupby(level="season"):
        x = x.to_numpy(dtype=float)
        n = len(x)
        b = min(block, n)
        starts = rng.integers(0, n, size=(n_boot, int(np.ceil(n / b))))
        weeks = ((starts[:, :, None] + np.arange(b)) % n).reshape(n_boot, -1)[:, :n]
        total += x[weeks].sum(axis=1)
    total = total[total[:, 1] > 0]
    return tuple(np.percentile(1 - total[:, 0] / total[:, 1], [2.5, 97.5]))


def auc(p, y):
    """Area under the ROC curve (probability that an epidemic week gets a higher forecast than a non-epidemic one)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def calibration_table(p, y, n_bins=5, min_count=5):
    """Mean announced probability vs observed frequency, by probability bin."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.round(np.linspace(0, 1, n_bins + 1), 10)
    b = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        if m.sum() >= min_count:
            rows.append({"bin": f"{edges[k]:.1f}-{edges[k + 1]:.1f}", "n": int(m.sum()),
                         "mean_forecast": p[m].mean(), "observed_frequency": y[m].mean()})
    return pd.DataFrame(rows)


def net_benefit(p, y, pt):
    """Net benefit of alerting when the probability reaches pt (decision curve analysis).

    NB = true alerts / n - false alerts / n * pt / (1 - pt): a false alert is weighted by the
    odds of the threshold, i.e. by how much the decision-maker is willing to act for nothing.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    alert = p >= pt
    tp = np.sum(alert & (y == 1))
    fp = np.sum(alert & (y == 0))
    return tp / n - fp / n * pt / (1 - pt)


def decision_curve(df, cols, y_col="y", thresholds=np.round(np.arange(0.05, 0.951, 0.05), 2)):
    """Net benefit by threshold for each forecast, plus 'always alert' and 'never alert'."""
    y = df[y_col].to_numpy(dtype=float)
    prev = y.mean()
    rows = []
    for pt in thresholds:
        r = {"threshold": round(float(pt), 2),
             "Always alert": prev - (1 - prev) * pt / (1 - pt),
             "Never alert": 0.0}
        for c in cols:
            r[c] = net_benefit(df[c].to_numpy(dtype=float), y, pt)
        rows.append(r)
    return pd.DataFrame(rows)


def qval(q, level):
    return q[np.isclose(Q_LEVELS, level)][0]


def qcol(q, level):
    return q[:, np.isclose(Q_LEVELS, level)][:, 0]


def wis(q, y):
    """Weighted interval score of a quantile forecast q (21 levels) for the observed value y."""
    med = np.interp(0.5, Q_LEVELS, q)
    score, k = 0.5 * abs(y - med), 0
    for lo in Q_LEVELS[Q_LEVELS < 0.5]:
        lower, upper = qval(q, lo), qval(q, round(1 - lo, 2))
        a = 2 * lo
        score += a / 2 * ((upper - lower) + 2 / a * max(lower - y, 0) + 2 / a * max(y - upper, 0))
        k += 1
    return score / (k + 0.5)


# =============================================================================
# 7. Spatial autocorrelation between regions (Moran's I)
# =============================================================================
# Regions sharing a border (INSEE codes, mainland France without Corsica)
NEIGHBOURS = {
    11: (24, 27, 28, 32, 44),
    24: (11, 27, 28, 52, 75, 84),
    27: (11, 24, 44, 84),
    28: (11, 24, 32, 52, 53),
    32: (11, 28, 44),
    44: (11, 27, 32),
    52: (24, 28, 53, 75),
    53: (28, 52),
    75: (24, 52, 76, 84),
    76: (75, 84, 93),
    84: (24, 27, 75, 76, 93),
    93: (76, 84),
}


def moran(maps, weights):
    """Moran's I of each map. maps: (n_maps, n_regions); weights: rows summing to 1."""
    z = maps - maps.mean(axis=1, keepdims=True)
    return ((z @ weights.T) * z).sum(axis=1) / (z ** 2).sum(axis=1)


def moran_test(table, n_perm=9999, seed=2026):
    """Mean Moran's I over several maps (one row per season or week, one column per region).

    Permutation test: the regions are shuffled on the map, in the same way for all rows, so that
    the dependence between successive weeks is preserved. One-sided p-value (neighbours more alike).
    """
    regions = list(table.columns)
    weights = np.array([[float(b in NEIGHBOURS[a]) for b in regions] for a in regions])
    weights /= weights.sum(axis=1, keepdims=True)
    x = table.dropna().to_numpy(dtype=float)
    x = x[x.std(axis=1) > 0]
    rng = np.random.default_rng(seed)
    observed = moran(x, weights).mean()
    null = np.array([moran(x[:, rng.permutation(len(regions))], weights).mean() for _ in range(n_perm)])
    return {"maps": len(x), "Moran's I": observed, "expected by chance": -1 / (len(regions) - 1),
            "p": (1 + np.sum(null >= observed)) / (n_perm + 1)}
