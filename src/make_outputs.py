#!/usr/bin/env python3
"""Build Figs. 1 to 3 and the LaTeX rows of Tables I and II from results/.

    python src/make_outputs.py

Writes to outputs/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "outputs"
CAPTURES = {  # folder: (name, color, marker)
    "aalto": ("Aalto", "#1F5FA8", "o"),
    "moniotr_us": ("Mon(IoT)r US", "#C05A00", "s"),
    "moniotr_uk": ("Mon(IoT)r UK", "#C05A00", "D"),
    "cic_idle": ("CIC Idle", "#2A7A6B", "^"),
    "cic_active": ("CIC Active", "#2A7A6B", "v"),
    "unsw2016": ("UNSW 2016", "#7B3F8C", "P"),
    "unsw2018": ("UNSW 2018", "#7B3F8C", "X"),
}
INTERVENTIONS = ["ros", "smote", "cap_1000", "drop_ambiguous", "drop_random", "majority_relabel"]


def num(v, digits, sign=False):
    t = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return "$" + (t.lstrip("+-") if float(t) == 0 else t) + "$"


def table1():
    rows = []
    for key, (name, _, _) in CAPTURES.items():
        s = json.loads((RES / "ambiguity" / key / "summary.json").read_text())
        rho = s["spearman_with_f1"]
        cells = [name, str(s["devices"]), f"{s['sessions']:,}".replace(",", "{,}"), f"{s['packets'] / 1000:.0f}k"]
        cells += [f"{100 * s[k]:.0f}" for k in ("ambiguous_test_share",)]
        cells += [f"{100 * s[k]:.1f}" for k in ("accuracy", "ceiling")] + [f"{100 * s['error_share_on_ambiguous']:.0f}"]
        for k in ("ambiguity", "volume", "ambiguity_given_volume", "volume_given_ambiguity"):
            lo, hi = rho[k]["ci95"]
            cells.append(f"{num(rho[k]['value'], 2)} [{num(lo, 2)}, {num(hi, 2)}]")
        rows.append(" & ".join(cells) + r" \\")
    (OUT / "results.tex").write_text("\n".join(rows) + "\n")


def table2():
    rows = []
    for key, (name, _, _) in CAPTURES.items():
        t = 100 * pd.read_csv(RES / "interventions" / key / "interventions.csv", index_col=0).macro_f1
        rows.append(" & ".join([name, f"{t['base']:.1f}"] + [num(t[k] - t["base"], 1, True) for k in INTERVENTIONS]) + r" \\")
    (OUT / "interventions.tex").write_text("\n".join(rows) + "\n")


def grid(ax):
    ax.grid(color="#D9D9D9", lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set(visible=True, color="#BFBFBF", linewidth=.7)


def figure1():
    fig, ax = plt.subplots(figsize=(3.4, 3.0), layout="constrained")
    for key, (name, color, marker) in CAPTURES.items():
        d = pd.read_csv(RES / "ambiguity" / key / "devices.csv")
        ax.scatter(100 * d.ambiguity, d.f1, s=15, color=color, marker=marker, alpha=.75, lw=0, label=name)
    ax.set(xlabel="Ambiguous packets of the device (%)", ylabel="Device F1", xlim=(-3, 103), ylim=(0, 1.05))
    grid(ax)
    fig.legend(loc="outside lower center", ncols=3, handletextpad=.2, columnspacing=.9)
    fig.savefig(OUT / "devices.pdf")


def figure2():
    """Two panels with different ranges but the same scale (0.16), so the slopes can be compared."""
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.5), sharex=True, layout="constrained")
    panels = [("accuracy_unambiguous", "Unambiguous packets", .84), ("accuracy_ambiguous", "Ambiguous packets", .42)]
    for ax, (column, title, low) in zip(axes, panels):
        for key, (name, color, marker) in CAPTURES.items():
            d = pd.read_csv(RES / "volume" / key / "volume.csv")
            second = key in ("moniotr_uk", "cic_active", "unsw2018")  # captures that share a color
            ax.plot(100 * d.fraction, d[column], color=color, marker=marker, ls="--" if second else "-", label=name,
                    ms=5 if marker in "PX" else 4, lw=1.2, mec="white", mew=.4)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set(ylim=(low, low + .16), yticks=[round(low + .04 * k, 2) for k in range(5)])
        grid(ax)
    axes[1].set(xlabel="Training sessions used (%)", xlim=(6, 104), xticks=[10, 20, 35, 50, 75, 100])
    fig.supylabel("Packet accuracy", fontsize=8.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, handletextpad=.4, columnspacing=.9, handlelength=2.2)
    fig.savefig(OUT / "volume.pdf")


def figure3():
    d = pd.read_csv(RES / "augmentation" / "scores.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.5), layout="constrained")
    styles = [("ctgan", "CTGAN", "#1F5FA8", "o", "-"), ("undersampling", "Undersampling only", "#2A7A6B", "^", "-"),
              ("ros", "ROS", "#C05A00", "s", "--"), ("smote", "SMOTE", "#7B3F8C", "D", "--")]
    for method, name, color, marker, ls in styles:
        g = d[d.method == method]
        big = method == "ctgan"  # the two upper curves overlap, so CTGAN is drawn as a wide line below
        ax.plot(g["size"] / 1000, 100 * g.macro_f1, color=color, marker=marker, ls=ls, ms=7 if big else 4, lw=3 if big else 1.2,
                alpha=.45 if big else 1, mec="white", mew=.4, label=name)
    ax.axhline(100 * d[d.method == "none"].macro_f1.iloc[0], color="black", lw=1, ls=":", label="No change", zorder=1)
    ax.set(xlabel="Target size per device (thousand packets)", ylabel="Packet-level macro F1 (%)", xlim=(.5, 12.5), ylim=(59, 68), xticks=[1, 2, 4, 6, 8, 10, 12])
    grid(ax)
    fig.legend(loc="outside lower center", ncols=3, handletextpad=.4, columnspacing=.9, handlelength=2.2)
    fig.savefig(OUT / "augmentation.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    table1(), table2(), figure1(), figure2(), figure3()
    print("written to", OUT)
