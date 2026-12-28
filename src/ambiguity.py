#!/usr/bin/env python3
"""Ambiguity versus volume (Table I, Fig. 1).

    python src/ambiguity.py data/aalto.csv.gz results/ambiguity/aalto --repeats 5
    python src/ambiguity.py data/moniotr.csv.gz results/ambiguity/us_to_uk --train-lab us --test-lab uk

Writes devices.csv (packets, ambiguity and F1 of each device) and summary.json."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import f1_score

from common import MIN_SESSIONS, ambiguous_vectors, drop_rare, features, folds, load, make_model


def partial_spearman(x, y, z):
    """Rank correlation of x and y after removing the linear effect of the ranks of z."""
    x, y, z = (rankdata(v) for v in (x, y, z))
    rx, ry = (v - np.polyval(np.polyfit(z, v, 1), z) for v in (x, y))
    return np.corrcoef(rx, ry)[0, 1]


def bootstrap_ci(fn, dev, n=4000):
    """95% interval from resampling devices."""
    rng = np.random.default_rng(0)
    q = [fn(dev.iloc[rng.integers(0, len(dev), len(dev))]) for _ in range(n)]
    return [float(v) for v in np.nanquantile(q, [.025, .975])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+")
    ap.add_argument("out")
    ap.add_argument("--only-lab")
    ap.add_argument("--train-lab")
    ap.add_argument("--test-lab")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--model", choices=["rf", "xgb"], default="rf")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.data, a.only_lab)
    if a.train_lab:
        d = d[d.lab.isin([a.train_lab, a.test_lab])]
        n = d.groupby(["label", "lab"]).session.nunique().unstack(fill_value=0)
        rare = list(n[n.min(axis=1) < MIN_SESSIONS].index)
        d = d[~d.label.isin(rare)].reset_index(drop=True)
    else:
        d, rare = drop_rare(d)

    preds, amb_share = [], []
    for rep in range(a.repeats):
        if a.train_lab:
            m = d.lab == a.test_lab
            parts = [(d[~m].reset_index(drop=True), d[m].reset_index(drop=True))]
        else:
            parts = folds(d, rep)
        for tr, te in parts:
            shared = ambiguous_vectors(tr)
            amb_share.append(tr.h.isin(shared).groupby(tr.label).mean())
            model = make_model(a.model, rep).fit(features(tr), tr.label.values)
            p = model.classes_[model.predict_proba(features(te)).argmax(1)]
            preds.append(pd.DataFrame({"rep": rep, "label": te.label.values, "pred": p, "amb": te.h.isin(shared).values}))
        print("repeat", rep, flush=True)

    p = pd.concat(preds)
    p["ok"] = p.label == p.pred
    names = sorted(d.label.unique())
    f1 = [pd.Series(f1_score(g.label, g.pred, average=None, labels=names), index=names) for _, g in p.groupby("rep")]
    dev = pd.DataFrame({"packets": d.groupby("label").size(), "ambiguity": pd.concat(amb_share, axis=1).mean(axis=1), "f1": pd.concat(f1, axis=1).mean(axis=1)})
    dev.rename_axis("device").to_csv(out / "devices.csv")
    stats = {
        "ambiguity": lambda t: spearmanr(t.ambiguity, t.f1)[0],
        "volume": lambda t: spearmanr(t.packets, t.f1)[0],
        "ambiguity_given_volume": lambda t: partial_spearman(t.ambiguity, t.f1, t.packets),
        "volume_given_ambiguity": lambda t: partial_spearman(t.packets, t.f1, t.ambiguity),
    }
    ceiling = d.groupby("h").label.agg(lambda s: s.value_counts().iloc[0]).sum() / len(d)
    summary = {
        "devices": len(names), "sessions": int(d.session.nunique()), "packets": len(d), "removed_devices": rare,
        "ambiguous_test_share": float(p.amb.mean()), "accuracy": float(p.ok.mean()), "ceiling": float(ceiling),
        "error_share_on_ambiguous": float(p.amb[~p.ok].mean()),
        "spearman_with_f1": {k: {"value": float(fn(dev)), "ci95": bootstrap_ci(fn, dev)} for k, fn in stats.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
