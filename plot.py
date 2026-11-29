"""Plot stored predictions and validation history without fitting another model."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crystals import ROOT

RESULTS = ROOT / "results"


def table(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def main():
    rows = [r for r in table("predictions.csv") if r["split"] == "test"]
    fields = ["target_n", "gnn_n", "composition_trees_n", "train_median_n"]
    actual, gnn, trees, median = (np.array([float(r[k]) for r in rows]) for k in fields)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained")
    left, right = axes
    upper = max(np.max(actual), np.max(gnn)) * 1.06
    lower = min(np.min(actual), np.min(gnn)) * 0.95
    left.set(xscale="log", yscale="log", xlim=(lower, upper), ylim=(lower, upper),
             xlabel="DFPT refractive index", ylabel="Graph model prediction",
             title=f"Unseen chemical systems · {len(rows)} crystals")
    left.plot([lower, upper], [lower, upper], color="0.5", lw=1, zorder=0)
    left.scatter(actual, gnn, s=12, color="#006974", alpha=0.46, linewidths=0)
    left.set_aspect("equal", adjustable="box")
    ticks = [t for t in [1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 200] if lower <= t <= upper]
    left.set_xticks(ticks, labels=[str(t) for t in ticks])
    left.set_yticks(ticks, labels=[str(t) for t in ticks])
    left.minorticks_off()
    for estimate, name, color in [(gnn, "Crystal graph", "#006974"), (trees, "Composition trees", "#bb5d39"),
                                  (median, "Training median", "#67727a")]:
        err = np.sort(np.abs(estimate - actual))
        right.step(err, np.arange(1, len(err) + 1) / len(err), label=name, color=color, lw=1.8)
    right.set(xscale="log", ylim=(0, 1.015), xlabel="Absolute error in refractive index",
              ylabel="Fraction of test crystals at or below error", title="Distribution of prediction errors")
    right.legend(loc="lower right", frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(visible=True, which="major", linewidth=0.4, alpha=0.35)
        axis.title.set_fontsize(11)
    fig.savefig(RESULTS / "heldout.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
