#!/usr/bin/env python3
"""Bring every device to the same number of packets with CTGAN.

    python src/ctgan_generate.py train.csv generated.csv --size 12000

train.csv has the 30 features and a Label column. Devices with more packets are sampled down.
A separate CTGAN is trained for each device with fewer packets, and its output is added to the real packets.
Needs the sdv package (pip install "sdv<2"). CTGAN has no fixed seed here, so every run gives other packets."""
import argparse

import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer

from extract import F


def table_metadata(d):
    """Columns with fewer than 10 values are categorical, the others numerical."""
    m = SingleTableMetadata()
    for c in d.columns:
        m.add_column(c, sdtype="categorical" if c == "Label" or d[c].dtype == object or d[c].nunique() < 10 else "numerical")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    d = pd.read_csv(a.train, low_memory=False)[F + ["Label"]].fillna(0)
    meta, parts = table_metadata(d), []
    for label, g in d.groupby("Label", sort=False):
        if len(g) > a.size:
            g = g.sample(n=a.size, random_state=42)
        elif len(g) < a.size:
            model = CTGANSynthesizer(metadata=meta, epochs=a.epochs)
            model.fit(g)
            new = model.sample(a.size - len(g))
            new["Label"] = label
            g = pd.concat([g, new])
        parts.append(g)
        print(label, len(g), flush=True)
    pd.concat(parts).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
