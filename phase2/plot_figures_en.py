"""English versions of the two phase-2 figures, redrawn from the saved results.

    python plot_figures_en.py      # -> results/predicted_vs_measured.png, results/exploration.png

Reads results/models.csv, results/layers.csv and results/explore.csv (written by
cost_model.py and explore_tcnn.py). Nothing is retrained or re-predicted: the plotting
code is the same as in those scripts, only the labels are in English. The French figures
(pred_vs_mes.png, explore.png) are left unchanged.
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
F_CPU = 180e6
BUDGET_MS = 20.0
REF = dict(w1=32, w2=48, depth=2, k=3, stages=2)            # tcnn_ap
ONE_AXIS = [dict(stages=3), dict(k=5), dict(depth=3), dict(w2=96)]


def name(w1, w2, depth, k, stages):
    return f"tcnn_v_{w1}_{w2}_d{depth}_k{k}_s{stages}"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_cost_model(path):
    rows_m = [{"arch": r["arch"], "cycles": float(r["cycles"]), "pred_loao": float(r["pred_loao"])}
              for r in read(os.path.join(RES, "models.csv"))]
    rows_l = [{"kind": r["kind"], "cycles": float(r["cycles"]), "pred_loao": float(r["pred_loao"])}
              for r in read(os.path.join(RES, "layers.csv"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    ax = axes[0]
    x = [r["cycles"] / F_CPU * 1e3 for r in rows_m]
    y = [r["pred_loao"] / F_CPU * 1e3 for r in rows_m]
    lim = max(x + y) * 1.1
    ax.plot([0, lim], [0, lim], color="#999", lw=1, zorder=0)
    ax.scatter(x, y, color="#2a6fdb", zorder=2)
    for r, xi, yi in zip(rows_m, x, y):
        ax.annotate(r["arch"], (xi, yi), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("measured latency (ms)"); ax.set_ylabel("predicted latency (ms)")
    ax.set_title("Whole models, each predicted without having seen it")

    ax = axes[1]
    colors = {"conv": "#2a6fdb", "conv_1x1": "#14a37f", "dw": "#e0752d", "fc": "#8a5cd1",
              "pool": "#c2417a", "mean": "#555", "softmax": "#aaa", "reshape": "#ccc"}
    seen = set()
    for l in rows_l:
        if not np.isfinite(l["pred_loao"]) or l["cycles"] < 1:
            continue
        k = l["kind"]
        ax.scatter(l["cycles"], l["pred_loao"], s=18, color=colors.get(k, "#000"),
                   label=None if k in seen else k)
        seen.add(k)
    lo, hi = 500, max(l["cycles"] for l in rows_l) * 2
    ax.plot([lo, hi], [lo, hi], color="#999", lw=1, zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("measured cycles"); ax.set_ylabel("predicted cycles")
    ax.set_title("Layers (same validation)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_exploration(path):
    rows = [{"name": r["name"], "stages": int(r["stages"]), "params": int(r["params"]),
             "pred_ms": float(r["pred_ms"])} for r in read(os.path.join(RES, "explore.csv"))]
    rows.sort(key=lambda r: r["pred_ms"])
    front, best = [], -1                       # same frontier rule as explore_tcnn.py
    for r in rows:
        if r["params"] > best:
            front.append(r); best = r["params"]
    by_name = {r["name"]: r for r in rows}
    ref = by_name[name(**REF)]
    picks = [by_name[name(**{**REF, **c})] for c in ONE_AXIS]

    fig, ax = plt.subplots(figsize=(8, 5))
    col = {2: "#2a6fdb", 3: "#e0752d"}
    for s in (2, 3):
        rr = [r for r in rows if r["stages"] == s]
        ax.scatter([r["pred_ms"] for r in rr], [r["params"] for r in rr], s=14, alpha=0.6,
                   color=col[s], label=f"{s} stages")
    ax.plot([r["pred_ms"] for r in front], [r["params"] for r in front], color="#333", lw=1, label="frontier")
    ax.scatter([r["pred_ms"] for r in picks], [r["params"] for r in picks], s=90, facecolors="none",
               edgecolors="#c2417a", lw=2, label="proposed")
    ax.scatter([ref["pred_ms"]], [ref["params"]], marker="*", s=200, color="#14a37f", label="tcnn_ap", zorder=5)
    ax.axvline(BUDGET_MS, color="#c00", ls="--", lw=1)
    ax.text(BUDGET_MS, ax.get_ylim()[1] * 0.9, " budget", color="#c00", fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("predicted latency on the board (ms)"); ax.set_ylabel("parameters")
    ax.set_title(f"{len(rows)} variants of tcnn_ap, latency predicted without training")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plot_cost_model(os.path.join(RES, "predicted_vs_measured.png"))
    plot_exploration(os.path.join(RES, "exploration.png"))
    print(f"-> {RES}/predicted_vs_measured.png, exploration.png")
