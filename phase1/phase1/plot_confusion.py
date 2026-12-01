"""
Matrice de confusion en image (PNG).

Utilisation :
    python plot_confusion.py                       # utilise confusion_matrix.npy (créé par train.py)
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
    cm = np.asarray(cm)
    row_tot = cm.sum(axis=1, keepdims=True)
    pct = cm / np.maximum(row_tot, 1)
    acc = np.trace(cm) / cm.sum()

    n = len(classes)
    big = n <= 6                                  # 4 classes : grandes cases ; 12 classes : plus compact
    side = 7.2 if big else 0.62 * n + 3.0
    fs_count, fs_pct, fs_tick = (14, 9.5, 11) if big else (9, 0 , 9)
    fig, ax = plt.subplots(figsize=(side, side - 1.0), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(pct, cmap=CMAP, vmin=0, vmax=1)

    for i in range(n):
        for j in range(n):
            dark_cell = pct[i, j] > 0.45
            color = TEXT_LIGHT if dark_cell else TEXT_DARK
            if not big and cm[i, j] == 0:
                continue                          # 12 classes : on n'écrit pas les zéros
            ax.text(j, i - (0.12 if big else 0), f"{cm[i, j]}", ha="center", va="center",
                    fontsize=fs_count, fontweight="bold", color=color)
            if big:
                ax.text(j, i + 0.2, f"{pct[i, j] * 100:.1f} %", ha="center", va="center",
                        fontsize=fs_pct, color=color if dark_cell else TEXT_MUTED)

    # Fines séparations entre les cases
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(n), classes, fontsize=fs_tick, color=TEXT_DARK, rotation=0 if big else 45,
                  ha="center" if big else "left")
    ax.set_yticks(range(n), classes, fontsize=fs_tick, color=TEXT_DARK)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cm", default="confusion_matrix.npy")
    ap.add_argument("--stats", default="norm_stats.json", help="pour lire les noms de classes")
    ap.add_argument("--out", default="confusion_matrix.png")
    args = ap.parse_args()

    classes = DEFAULT_CLASSES
    if os.path.exists(args.stats):
        classes = json.load(open(args.stats))["classes"]
    plot_confusion(np.load(args.cm), classes, args.out)
