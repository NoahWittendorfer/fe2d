"""Shared benchmark helpers: import path, plot style, CSV and figure output."""
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

for _name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "2")          # more threads were slower for these problem sizes
sys.stdout.reconfigure(encoding="utf-8")      # Greek letters on a Windows console

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
INK, INK_2, SURFACE = "#191919", "#666666", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]
# one fixed colour and marker per element type (colour-blind-safe order)
STYLE = {"T3": {"color": "#257de0", "marker": "o"},
         "Q4": {"color": "#f47230", "marker": "s"},
         "Q8": {"color": "#00b894", "marker": "D"}}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK,
    "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left",
    "axes.grid": True, "axes.grid.which": "major", "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False, "font.size": 9,
})


def figure(rows, cols, title):
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.0 * rows), layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    return fig, axes


def save_figure(fig, name):
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / f"{name}.png", dpi=150)
    plt.close(fig)


def save_csv(name, header, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows([f"{v:.8g}" if isinstance(v, float) else v for v in row] for row in rows)
