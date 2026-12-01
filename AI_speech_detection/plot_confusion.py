"""
Matrice de confusion en image (PNG).

Utilisation :
    python plot_confusion.py                       # utilise cnn/confusion_matrix.npy (créé par Training.py)
    python plot_confusion.py --out cm.png

Chaque case affiche le nombre d'exemples et le pourcentage de la ligne
(= part des vrais exemples de cette classe). La couleur suit ce pourcentage :
la diagonale foncée = bonnes réponses, les cases hors diagonale = confusions.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # pas besoin d'écran
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DEFAULT_CLASSES = ["yes", "no", "silence", "unknown"]

# Palette séquentielle bleue (clair = peu, foncé = beaucoup)
BLUES = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUES)
TEXT_DARK, TEXT_LIGHT, TEXT_MUTED = "#0b0b0b", "#ffffff", "#52514e"
SURFACE = "#fcfcfb"


def plot_confusion(cm, classes, out_path, title="Matrice de confusion — jeu de test"):
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    cm = np.asarray(cm)
    row_tot = cm.sum(axis=1, keepdims=True)
    pct = cm / np.maximum(row_tot, 1)
    acc = np.trace(cm) / cm.sum()

    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(pct, cmap=CMAP, vmin=0, vmax=1)

    n = len(classes)
    for i in range(n):
        for j in range(n):
            dark_cell = pct[i, j] > 0.45
            color = TEXT_LIGHT if dark_cell else TEXT_DARK
            ax.text(j, i - 0.12, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=14, fontweight="bold", color=color)
            ax.text(j, i + 0.2, f"{pct[i, j] * 100:.1f} %", ha="center", va="center",
                    fontsize=9.5, color=color if dark_cell else TEXT_MUTED)

    # Fines séparations entre les cases
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(n), classes, fontsize=11, color=TEXT_DARK)
    ax.set_yticks(range(n), classes, fontsize=11, color=TEXT_DARK)
    ax.tick_params(length=0)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("Classe prédite", fontsize=11, color=TEXT_MUTED, labelpad=10)
    ax.set_ylabel("Vraie classe", fontsize=11, color=TEXT_MUTED, labelpad=10)
    for s in ax.spines.values():
        s.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Part des vrais exemples de la ligne", color=TEXT_MUTED, fontsize=9.5)
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f} %"))
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8.5, length=0)
    cbar.outline.set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", color=TEXT_DARK, x=0.06, ha="left", y=0.98)
    fig.text(0.06, 0.925, f"Précision globale : {acc * 100:.1f} %  ·  {cm.sum()} exemples",
             fontsize=10, color=TEXT_MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"-> {out_path}")


def plot_comparison(cm_a, cm_b, classes, out_path, name_a="float32", name_b="int8"):
    """Deux matrices côte à côte (pourcentages par ligne) + différence B - A."""
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    cms = [np.asarray(cm_a), np.asarray(cm_b)]
    pcts = [c / np.maximum(c.sum(axis=1, keepdims=True), 1) for c in cms]
    diff = pcts[1] - pcts[0]
    n = len(classes)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), dpi=150, facecolor=SURFACE)
    panels = [(pcts[0], cms[0], f"{name_a} — précision {np.trace(cms[0]) / cms[0].sum() * 100:.1f} %", CMAP, 0, 1),
              (pcts[1], cms[1], f"{name_b} — précision {np.trace(cms[1]) / cms[1].sum() * 100:.1f} %", CMAP, 0, 1),
              (diff, None, f"Différence ({name_b} − {name_a}), points de %", "RdBu", -0.2, 0.2)]
    for ax, (m, cnt, ttl, cmap, lo, hi) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.imshow(m, cmap=cmap, vmin=lo, vmax=hi)
        for i in range(n):
            for j in range(n):
                if cnt is not None:
                    txt = f"{cnt[i, j]}\n{m[i, j] * 100:.1f} %"
                    col = TEXT_LIGHT if m[i, j] > 0.45 else TEXT_DARK
                else:
                    txt = f"{m[i, j] * 100:+.1f}"
                    col = TEXT_DARK
                ax.text(j, i, txt, ha="center", va="center", fontsize=10, color=col)
        ax.set_xticks(range(n), classes, fontsize=10)
        ax.set_yticks(range(n), classes, fontsize=10)
        ax.set_xlabel("Classe prédite", color=TEXT_MUTED)
        ax.set_ylabel("Vraie classe", color=TEXT_MUTED)
        ax.set_title(ttl, fontsize=11, fontweight="bold", color=TEXT_DARK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"-> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cm", default="cnn/confusion_matrix.npy")
    ap.add_argument("--stats", default="cnn/norm_stats.json", help="pour lire les noms de classes")
    ap.add_argument("--out", default="cnn/confusion_matrix_float32.png")
    args = ap.parse_args()

    classes = DEFAULT_CLASSES
    if os.path.exists(args.stats):
        classes = json.load(open(args.stats))["classes"]
    plot_confusion(np.load(args.cm), classes, args.out)