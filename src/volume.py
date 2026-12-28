#!/usr/bin/env python3
"""Where does more training data help? (Fig. 2)

    python src/volume.py data/aalto.csv.gz results/volume/aalto

Training sessions are removed at random within each device. Test packets are split into ambiguous
and unambiguous ones, always with respect to the full training fold. Writes volume.csv."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import ambiguous_vectors, drop_rare, features, folds, load, make_model, sessions

FRACTIONS = (.1, .2, .35, .5, .75, 1.)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+")
    ap.add_argument("out")
    ap.add_argument("--only-lab")
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    d, _ = drop_rare(load(a.data, a.only_lab))
    rows = []
    for rep in range(a.repeats):
        for full, te in folds(d, rep):
            amb = te.h.isin(ambiguous_vectors(full)).values
            s = sessions(full)
            order = s.sample(frac=1, random_state=rep).groupby("label").cumcount()
            size = s.groupby("label").label.transform("size").reindex(order.index)
            for fr in FRACTIONS:
                keep = order.index[(order < np.maximum(1, np.ceil(fr * size))).values]
                t = full[full.session.isin(set(keep))]
                p = make_model("rf", rep).fit(features(t), t.label.values).predict(features(te))
                ok = p == te.label.values
                rows.append((fr, len(t), ok.mean(), f1_score(te.label, p, average="macro"), ok[amb].mean(), ok[~amb].mean()))
        print("repeat", rep, flush=True)
    cols = ["fraction", "train_packets", "accuracy", "macro_f1", "accuracy_ambiguous", "accuracy_unambiguous"]
    r = pd.DataFrame(rows, columns=cols).groupby("fraction").mean()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    r.to_csv(Path(a.out) / "volume.csv")
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
