#!/usr/bin/env python3
"""Oversampling, capping and cleaning the training data (Table II).

    python src/interventions.py data/aalto.csv.gz results/interventions/aalto

Only the training folds are changed. Writes interventions.csv."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from common import drop_rare, features, folds, load, make_model


def training_sets(tr, seed):
    x, y = features(tr), tr.label.values
    amb = (tr.groupby("h").label.transform("nunique") > 1).values
    majority = tr.groupby("h").label.transform(lambda s: s.value_counts().index[0]).values
    keep = np.zeros(len(tr), bool)
    keep[np.random.default_rng(seed).permutation(len(tr))[: (~amb).sum()]] = True
    n = pd.Series(y).value_counts()
    cap = {c: min(k, 1000) for c, k in n.items()}
    yield "base", (x, y)
    yield "ros", RandomOverSampler(random_state=seed).fit_resample(x, y)
    yield "smote", SMOTE(random_state=seed, k_neighbors=min(5, n.min() - 1)).fit_resample(x, y)
    yield "cap_1000", RandomUnderSampler(sampling_strategy=cap, random_state=seed).fit_resample(x, y)
    yield "drop_ambiguous", (x[~amb], y[~amb])
    yield "drop_random", (x[keep], y[keep])
    yield "majority_relabel", (x, majority)


def session_correct(te, proba, classes):
    """Combine the class probabilities of all packets in a session."""
    g = pd.DataFrame(np.log(proba + 1e-2)).groupby(te.session.values).sum()
    pred = pd.Series(classes[g.values.argmax(1)], index=g.index)
    return pred == te.groupby("session").label.first().reindex(g.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+")
    ap.add_argument("out")
    ap.add_argument("--only-lab")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--model", choices=["dt", "rf"], default="dt")
    a = ap.parse_args()
    d, _ = drop_rare(load(a.data, a.only_lab))
    pred, sess = {}, {}
    for rep in range(a.repeats):
        for tr, te in folds(d, rep):
            for name, (x, y) in training_sets(tr, rep):
                m = DecisionTreeClassifier(random_state=rep) if a.model == "dt" else make_model("rf", rep)
                m.fit(x, y)
                proba = m.predict_proba(features(te))
                pred.setdefault(name, []).append(pd.DataFrame({"rep": rep, "true": te.label.values, "pred": m.classes_[proba.argmax(1)]}))
                sess.setdefault(name, []).append(session_correct(te, proba, m.classes_))
        print("repeat", rep, flush=True)
    rows = []
    for name in pred:
        p = pd.concat(pred[name])
        rows.append({"training": name, "macro_f1": np.mean([f1_score(g.true, g.pred, average="macro") for _, g in p.groupby("rep")]),
                     "accuracy": (p.true == p.pred).mean(), "session_accuracy": pd.concat(sess[name]).mean()})
    r = pd.DataFrame(rows).set_index("training")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    r.to_csv(Path(a.out) / "interventions.csv")
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
