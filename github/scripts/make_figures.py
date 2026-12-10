#!/usr/bin/env python3
"""Step 7: figures from the summary tables.

  accuracy_vs_compute.pdf/.png  (7.16 in wide, two panels) test mAP50 against GFLOPs:
                                (a) RGB only vs. the 4-channel and ACM fusion designs,
                                (b) the joint models (one model for both bands) scored on RGB and on NIR,
                                    with the selected model (joint YOLO26-l) ringed
  accuracy_vs_compute_lncs.pdf  (4.8 in wide) same, for single-column layouts

  python scripts/make_figures.py                                   # from <work>/results/summary.json
  python scripts/make_figures.py --results-dir results --out figures   # the paper's figures
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import paths  # noqa: E402

# Categorical slots 1-3 of the validated reference palette (distinguishable under colour-vision
# deficiency); markers and direct labels give a second, colour-independent encoding.
SERIES_A = [("rgb", "RGB only", "#2a78d6", "o", "-"),
            ("rgbn", "RGB+NIR, 4-channel", "#eb6834", "s", "-"),
            ("acm", "RGB+NIR, ACM fusion", "#1baf7a", "^", "-")]
SERIES_B = [("joint@rgb", "Joint, scored on RGB", "#2a78d6", "o", "-"),
            ("joint@nir", "Joint, scored on NIR", "#6f6e6a", "D", "--")]
SELECTED = "yolo26l"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def series(rows, key):
    """Rows of one series: plain YOLO26 / RT-DETR-L sizes only (the CFT, gated-ACM and control variants are left out)."""
    plain = lambda a: a in ("yolo26n", "yolo26s", "yolo26m", "yolo26l", "rtdetr-l")
    if key == "acm":
        sel = [r for r in rows if r["arch"].endswith("-acm") and r["eval_on"] == "rgbn"]
    elif key.startswith("joint@"):
        sel = [r for r in rows if plain(r["arch"]) and r["input"] == "joint" and r["eval_on"] == key[6:]]
    else:
        sel = [r for r in rows if plain(r["arch"]) and r["input"] == key and r["eval_on"] == key]
    return sorted(sel, key=lambda r: r["gflops"])


def size_name(arch):
    return "RT-DETR-L" if arch.startswith("rtdetr") else "YOLO26-" + arch.replace("-acm", "")[-1]


def panel(ax, rows, specs, label_key):
    for key, label, color, marker, ls in specs:
        pts = series(rows, key)
        yolo = [r for r in pts if r["arch"].startswith("yolo26")]
        detr = [r for r in pts if r["arch"].startswith("rtdetr")]
        if yolo:
            ax.errorbar([r["gflops"] for r in yolo], [r["map50"] for r in yolo], yerr=[r["map50_sd"] for r in yolo],
                        color=color, marker=marker, ms=5, lw=1.4, ls=ls, capsize=2, elinewidth=0.8, label=label,
                        mec="white", mew=0.8)
        for r in detr:
            ax.errorbar([r["gflops"]], [r["map50"]], yerr=[r["map50_sd"]], color=color, marker=marker, ms=6,
                        mfc="white", mew=1.4, capsize=2, elinewidth=0.8, lw=0)
    offsets = {"n": ((6, -9), "left"), "s": ((0, 7), "center"), "m": ((-8, 2), "right"), "l": ((-3, 10), "right"),
               "L": ((0, 8), "center")}
    for r in series(rows, label_key):  # size labels once, on the first series
        name = size_name(r["arch"])
        xy, ha = offsets[name[-1]]
        ax.annotate(name, (r["gflops"], r["map50"]), xytext=xy, textcoords="offset points", ha=ha, fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ticks = [5, 10, 20, 50, 100]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("GFLOPs at 640×640 (log scale)")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, handlelength=2.2)


def ring_selected(ax, rows):
    for key in ("joint@rgb", "joint@nir"):
        for r in series(rows, key):
            if r["arch"] == SELECTED:
                ax.plot([r["gflops"]], [r["map50"]], "o", ms=13, mfc="none", mec=INK, mew=0.9, zorder=5)
    r = [r for r in series(rows, "joint@nir") if r["arch"] == SELECTED][0]
    ax.annotate("selected", (r["gflops"], r["map50"]), xytext=(0, -16), textcoords="offset points", ha="center",
                fontsize=6.5, color=INK)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    paths.configure_from_args(args)
    rdir = Path(args.results_dir) if args.results_dir else paths.results_dir()
    out = Path(args.out) if args.out else paths.figures_dir()
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((rdir / "summary.json").read_text())["rows"]
    style()
    for name, size in (("accuracy_vs_compute.pdf", (7.16, 2.35)), ("accuracy_vs_compute_lncs.pdf", (4.8, 2.1))):
        fig, axes = plt.subplots(1, 2, figsize=size, constrained_layout=True, sharey=True)
        panel(axes[0], rows, SERIES_A, "rgb")
        panel(axes[1], rows, SERIES_B, "joint@rgb")
        ring_selected(axes[1], rows)
        axes[0].set_title("(a) RGB vs. fusing RGB and NIR", fontsize=8)
        axes[1].set_title("(b) One joint model for both bands", fontsize=8)
        axes[0].set_ylabel("Test mAP50 (3 seeds)")
        fig.savefig(out / name)
        if "lncs" not in name:
            fig.savefig(out / name.replace(".pdf", ".png"), dpi=200)
        plt.close(fig)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
