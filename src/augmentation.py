#!/usr/bin/env python3
"""CTGAN and other ways to bring every device to the same number of training packets (Fig. 3).

    python src/augmentation.py data/aalto.csv.gz results/augmentation

Uses the folds and the decision tree of Table II. Only the training folds are changed. For a target size S,
devices with more than S packets are sampled down to S. Devices with fewer packets keep all of them and are then
left as they are (undersampling), filled up with copies (ros), with SMOTE (smote) or with CTGAN packets (ctgan).
All four start from the same real packets. One CTGAN is trained per device and fold, on the real training packets
of the device. Needs requirements-ctgan.txt. A CTGAN run is seeded per device, but other library versions can give
other packets.

Writes scores.csv, folds.csv (macro F1 per fold) and generated.csv (checks of the generated packets;
test_packets_seen is the share of real test packets of the fold whose vector occurs in the training data). The
generated packets are kept in <out>/generated, so an interrupted run continues where it stopped."""
import argparse, time, warnings, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from common import drop_rare, folds, load
from featureset import F

SIZES = (1000, 2000, 4000, 6000, 8000, 10000, 12000)
METHODS = ("undersampling", "ros", "smote", "ctgan")


def generate(job):
    """Train a CTGAN on the packets of one device and save n generated packets."""
    path, x, kinds, n, epochs, seed = job
    if path.exists():
        return path.stem, 0.0
    import torch
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    t, meta = time.time(), SingleTableMetadata()
    for c, k in kinds.items():
        meta.add_column(c, sdtype=k)
    m = CTGANSynthesizer(metadata=meta, epochs=epochs, cuda=False)
    m.fit(x)
    new = m.sample(n)[F]
    tmp = path.with_suffix(".tmp")
    new.to_csv(tmp, index=False, compression="gzip")
    tmp.rename(path)
    return path.stem, time.time() - t


def jobs(tr, folder, rep, k, epochs):
    # as in the first version of this test: columns with fewer than 10 values are categorical
    kinds = {c: "categorical" if tr[c].nunique() < 10 else "numerical" for c in F}
    for i, (label, g) in enumerate(tr.groupby("label")):
        if len(g) < max(SIZES):
            yield folder / f"r{rep}_k{k}_d{i:02d}.csv.gz", g[F].reset_index(drop=True), kinds, max(SIZES) - len(g), epochs, zlib.crc32(f"{rep}|{k}|{label}".encode()) % 2**31


def enlarged(tr, folder, rep, k, size, method):
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    rng = np.random.default_rng(1000 * rep + k)
    xs, ys = [], []
    for i, (label, g) in enumerate(tr.groupby("label")):
        x = g[F].values.astype(np.float32)[rng.permutation(len(g))[:size]]
        if method == "ctgan" and len(g) < size:
            x = np.vstack([x, pd.read_csv(folder / f"r{rep}_k{k}_d{i:02d}.csv.gz")[F].values[:size - len(g)].astype(np.float32)])
        xs.append(x)
        ys.append(np.full(len(x), label, object))
    x, y = np.vstack(xs), np.concatenate(ys)
    if method in ("ros", "smote"):
        few = {c: size for c, n in zip(*np.unique(y, return_counts=True)) if n < size}
        if few:
            s = RandomOverSampler(sampling_strategy=few, random_state=rep) if method == "ros" else SMOTE(sampling_strategy=few, random_state=rep)
            x, y = s.fit_resample(x, y)
    return x, y


def check(tr, te, folder, rep, k):
    """Compare the generated packets, and the real test packets, with the real training packets."""
    vec = lambda d: pd.util.hash_pandas_object(d[F].astype(np.float32).round(6), index=False).values
    real = pd.DataFrame({"h": vec(tr), "label": tr.label.values})
    known, amb = set(real.h), real.groupby("h").label.nunique()
    amb = set(amb[amb > 1].index)
    seen = np.mean([v in known for v in vec(te)])
    for i, (label, g) in enumerate(tr.groupby("label")):
        p = folder / f"r{rep}_k{k}_d{i:02d}.csv.gz"
        if p.exists():
            x = pd.read_csv(p)
            h = vec(x)
            new = np.array([v not in known for v in h])
            both = ((x.TCP_dataofs > 0) & (x.UDP_len > 0)).values
            yield {"repeat": rep, "fold": k, "device": label, "real": len(g), "generated": len(x), "new_vectors": int(new.sum()),
                   "ambiguous": sum(v in amb for v in h), "tcp_and_udp": int(both.sum()), "tcp_and_udp_new": int((both & new).sum()), "test_packets_seen": seen}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("out", type=Path)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    folder = a.out / "generated"
    folder.mkdir(parents=True, exist_ok=True)
    d, _ = drop_rare(load([a.data]))
    parts = [(rep, k, tr, te) for rep in range(a.repeats) for k, (tr, te) in enumerate(folds(d, rep))]
    todo = [j for rep, k, tr, _ in parts for j in jobs(tr, folder, rep, k, a.epochs)]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as e:
        for i, (name, s) in enumerate(e.map(generate, todo), 1):
            print(f"{i}/{len(todo)} {name} {s:.0f} s, total {(time.time() - t) / 60:.0f} min", flush=True)
    pred, per, checks = [], [], []
    for rep, k, tr, te in parts:
        checks += check(tr, te, folder, rep, k)
        x = tr[F].values.astype(np.float32)
        for size, method in [(0, "none")] + [(s, m) for s in SIZES for m in METHODS]:
            u, v = (x, tr.label.values) if not size else enlarged(tr, folder, rep, k, size, method)
            p = DecisionTreeClassifier(random_state=rep).fit(u, v).predict(te[F].values.astype(np.float32))
            pred.append(pd.DataFrame({"method": method, "size": size, "repeat": rep, "true": te.label.values, "pred": p}))
            per.append({"method": method, "size": size, "repeat": rep, "fold": k, "train_packets": len(v), "macro_f1": f1_score(te.label.values, p, average="macro")})
        print("scored", rep, k, flush=True)
    r = pd.concat(pred)
    s = pd.Series({(m, n, q): f1_score(g.true, g.pred, average="macro") for (m, n, q), g in r.groupby(["method", "size", "repeat"])})
    s.index.names = ["method", "size", "repeat"]
    s = s.groupby(["method", "size"]).mean().rename("macro_f1").reset_index()
    s.to_csv(a.out / "scores.csv", index=False)
    pd.DataFrame(per).to_csv(a.out / "folds.csv", index=False)
    pd.DataFrame(checks).to_csv(a.out / "generated.csv", index=False)
    print(s.pivot(index="size", columns="method", values="macro_f1").round(4).to_string())


if __name__ == "__main__":
    main()
