#!/usr/bin/env python3
"""Check a training set that was enlarged with CTGAN.

    python src/ctgan_check.py train.csv generated.csv [--test test.csv]

Counts the packets that do not occur in the real training data, and how many of them have both a TCP header
length and a UDP length above zero. A real packet cannot have both. With --test it also compares the macro F1
of a decision tree (mean of 10 seeds). All files must come from the same version of the feature extractor."""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from extract import F


def read(path):
    d = pd.read_csv(path, low_memory=False)
    return d[F].fillna(0).round(6), d.Label


def tcp_and_udp(x):
    return (x.TCP_dataofs > 0) & (x.UDP_len > 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train")
    ap.add_argument("generated")
    ap.add_argument("--test")
    a = ap.parse_args()
    (x, y), (gx, gy) = read(a.train), read(a.generated)
    known = set(map(tuple, x.values))
    new = gx[[tuple(v) not in known for v in gx.values]]
    print("packets in the enlarged set:", len(gx))
    print("not in the real data:", len(new))
    print(f"of these, with TCP and UDP fields: {tcp_and_udp(new).mean():.4f}")
    print("real packets with TCP and UDP fields:", int(tcp_and_udp(x).sum()))
    if a.test:
        tx, ty = read(a.test)
        for name, (u, v) in {"real": (x, y), "enlarged": (gx, gy)}.items():
            s = [f1_score(ty, DecisionTreeClassifier(random_state=i).fit(u.values, v).predict(tx.values), average="macro") for i in range(10)]
            print(f"macro F1, {name}: {np.mean(s):.4f}")


if __name__ == "__main__":
    main()
