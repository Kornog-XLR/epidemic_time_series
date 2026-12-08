"""
Compute and archive the forecasts issued from the last week of saved data.

    python dashboard/archive_forecasts.py chronos      (or: timestral)

No network access to Sentiweb: the script reads dashboard/data/. It writes
dashboard/forecasts/<data week>/<model>/ with
    quantiles.csv       forecast incidence, 21 quantiles, next 16 weeks
    probabilities.csv   probability of the epidemic phase h weeks after the last data week
    metadata.json       computation time, exact model version, fingerprint of data and code
An existing archive is never overwritten. The proof of date is the commit pushed
to the public repository before Sentinelles publishes the following week.
"""
import datetime as dt
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

import previ_grippe as pg

ROOT = Path(__file__).resolve().parent
FILES = {"PAY": ROOT / "data" / "sentinelles_inc3_PAY.csv", "RDD": ROOT / "data" / "sentinelles_inc3_RDD.csv"}
HORIZONS = [1, 2, 4, 6, 8]          # 8 weeks: exploratory
K_FORECAST = 16
SERFLING = dict(n_seasons=10, exclude_pct=85, level=0.90, harmonics=2, min_seasons=5)
MODELS = {"chronos": pg.Chronos3Model, "timestral": pg.TimestralModel}


def sha256(path):
    """Fingerprint of a text file, identical whatever the line endings (Windows or Linux)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(model_key):
    nat = pg.standardize(pg.load_sentinelles(FILES["PAY"]))
    reg = pg.standardize(pg.load_sentinelles(FILES["RDD"]))
    series = {"FR": ("France", nat)}
    series.update({str(g): (name, reg[reg["geo"].astype(int) == g]) for g, name in pg.REGIONS.items()})

    t = nat.dropna(subset=["inc100"])["date"].max()
    week = f"{t.isocalendar()[0]}w{t.isocalendar()[1]:02d}"
    out = ROOT / "forecasts" / week / MODELS[model_key].name
    if out.exists():
        sys.exit(f"{out} already exists: an archive is never overwritten.")

    model = MODELS[model_key]()
    season = int(pg.season_of([t])[0])
    q_rows, p_rows = [], []
    for geo, (name, df) in series.items():
        g = df.set_index("date")
        if pd.isna(g["inc100"].get(t)):
            sys.exit(f"{name}: no data for {week}")
        thr, ph = pg.epidemic_phases(df, [season, season + 1], **SERFLING)
        threshold = thr.set_index("date")["threshold"]
        q = model.predict(pg.make_context(g, t), K_FORECAST)
        for k in range(K_FORECAST):
            q_rows.append({"geo": geo, "name": name, "target": (t + pd.Timedelta(weeks=k + 1)).date(), "h": k + 1,
                           **{f"q{level:.2f}": round(v, 2) for level, v in zip(pg.Q_LEVELS, q[k])}})
        started = ph.loc[(ph["season"] == season) & ph["epidemic"], "date"].min()
        row = {"geo": geo, "name": name, "data_week": week, "inc100": g.at[t, "inc100"],
               "threshold": round(threshold[t], 1),
               "onset_observed": "" if pd.isna(started) else f"{started.isocalendar()[0]}w{started.isocalendar()[1]:02d}"}
        row.update({f"p_h{h}": round(pg.prob_epidemic(q, t, h, g, threshold), 4) for h in HORIZONS})
        p_rows.append(row)

    meta = {
        "computed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_week": week,
        "data_published_at": {k: str(pg.publication_date(f)) for k, f in FILES.items()},
        "model_id": model.model_id,
        "model_revision": model.revision,
        "packages": {p: version(p) for p in model.packages},
        "python": platform.python_version(),
        "serfling": SERFLING,
        "onset_first_week": pg.ONSET_FIRST_WEEK,
        "sha256": {f.name: sha256(f) for f in [*FILES.values(), ROOT / "previ_grippe.py", Path(__file__)]},
    }
    out.mkdir(parents=True)
    pd.DataFrame(q_rows).to_csv(out / "quantiles.csv", index=False, lineterminator="\n")
    pd.DataFrame(p_rows).to_csv(out / "probabilities.csv", index=False, lineterminator="\n")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(pd.DataFrame(p_rows).to_string(index=False))
    print("Archived in", out)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        sys.exit(__doc__)
    main(sys.argv[1])
