"""
PHASE 2 — Exploration : prédire la latence de beaucoup de variantes de tcnn_ap, sans entraînement.

La latence ne dépend que de la forme du réseau, pas de ses poids : chaque variante est construite
avec des poids aléatoires, convertie en int8, puis passée au modèle de coût (cost_model.py).
On obtient en quelques minutes la latence prédite, le nombre de paramètres et de MACs de chaque variante.

La précision, elle, ne se prédit pas. Le script propose donc un plan d'entraînement simple :
partir de tcnn_ap et ne changer qu'UN paramètre à la fois (étages, noyau, profondeur, largeur),
pour savoir ce que chaque direction rapporte en précision pour chaque milliseconde dépensée.

Utilisation :
    python cost_model.py          # d'abord, si results/cost_model.json n'existe pas
    python explore_tcnn.py        # -> results/explore.csv, explore.png, EXPLORATION.md
"""
import argparse, csv, itertools, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase1", "phase1"))   # models.py de la phase 1
import models                                                       # noqa: E402
import cost_model                                                   # noqa: E402

# Grille explorée. tcnn_ap = (32, 48, depth 2, k 3, 2 étages).
GRID = {
    "w1": [16, 24, 32, 48, 64],
    "w2": [32, 48, 64, 96],
    "depth": [1, 2, 3],
    "k": [3, 5],
    "stages": [2, 3],
}
BUDGET_MS = 20.0
REF = dict(w1=32, w2=48, depth=2, k=3, stages=2)            # tcnn_ap
ONE_AXIS = [("un 3e étage", dict(stages=3)), ("noyau 5 au lieu de 3", dict(k=5)),
            ("3 conv par étage au lieu de 2", dict(depth=3)), ("2e étage 2 fois plus large", dict(w2=96))]
N_CLASSES = 12


def to_int8_tflite(model, n_calib=20):
    """Conversion int8 comme quantize.py (lot de 1, entrée/sortie int8), calibrée sur du bruit :
    les valeurs des poids et des échelles n'ont aucun effet sur la latence."""
    import tensorflow as tf
    i = tf.keras.Input(shape=model.input_shape[1:], batch_size=1)
    fixed = tf.keras.Model(i, model(i, training=False))
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    rng = np.random.default_rng(0)
    conv.representative_dataset = lambda: ([rng.normal(size=(1,) + model.input_shape[1:]).astype(np.float32)]
                                           for _ in range(n_calib))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    cm = json.load(open(os.path.join(args.out, "cost_model.json")))
    tmp = os.path.join(args.out, "_tmp.tflite")

    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    configs = [c for c in configs if c["w2"] >= c["w1"]]   # on n'élargit jamais en rétrécissant
    print(f"{len(configs)} variantes à évaluer")
    rows, t0 = [], time.time()
    for n, c in enumerate(configs, 1):
        name = models.tcnn_v_name(**c)
        m = models.build(name, N_CLASSES)
        blob = to_int8_tflite(m)
        open(tmp, "wb").write(blob)
        ms, layers = cost_model.predict_tflite(cm, tmp)
        rows.append({"name": name, **c, "params": int(m.count_params()),
                     "macs": int(sum(l["macs"] for l in layers)), "model_bytes": len(blob),
                     "pred_ms": round(ms, 3), "in_budget": ms <= BUDGET_MS})
        if n % 20 == 0:
            print(f"  {n}/{len(configs)}  ({time.time() - t0:.0f} s)")
    os.remove(tmp)

    rows.sort(key=lambda r: r["pred_ms"])
    with open(os.path.join(args.out, "explore.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # Frontière : pour chaque latence, aucune variante plus rapide n'a plus de paramètres
    front, best = [], -1
    for r in rows:
        if r["params"] > best:
            front.append(r); best = r["params"]
    by_name = {r["name"]: r for r in rows}
    ref = by_name[models.tcnn_v_name(**REF)]
    picks = []
    for label, change in ONE_AXIS:
        r = by_name[models.tcnn_v_name(**{**REF, **change})]
        r["change"] = label
        picks.append(r)

    plot(rows, front, picks, ref, os.path.join(args.out, "explore.png"))
    report(rows, front, picks, ref, os.path.join(args.out, "EXPLORATION.md"))
    print(f"\n{sum(r['in_budget'] for r in rows)} / {len(rows)} variantes dans le budget de {BUDGET_MS:.0f} ms")
    print(f"référence tcnn_ap : prédit {ref['pred_ms']:.2f} ms (mesuré 4,85 ms), {ref['params']} paramètres")
    print("Variantes proposées pour l'entraînement :")
    for r in picks:
        print(f"  {r['name']:<26s} {r['change']:<30s} {r['pred_ms']:6.2f} ms  {r['params']:>7,d} param.")
    print(f"-> {args.out}/explore.csv, explore.png, EXPLORATION.md")


def plot(rows, front, picks, ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    col = {2: "#2a6fdb", 3: "#e0752d"}
    for s in (2, 3):
        rr = [r for r in rows if r["stages"] == s]
        ax.scatter([r["pred_ms"] for r in rr], [r["params"] for r in rr], s=14, alpha=0.6,
                   color=col[s], label=f"{s} étages")
    ax.plot([r["pred_ms"] for r in front], [r["params"] for r in front], color="#333", lw=1, label="frontière")
    ax.scatter([r["pred_ms"] for r in picks], [r["params"] for r in picks], s=90, facecolors="none",
               edgecolors="#c2417a", lw=2, label="proposées")
    ax.scatter([ref["pred_ms"]], [ref["params"]], marker="*", s=200, color="#14a37f", label="tcnn_ap", zorder=5)
    ax.axvline(BUDGET_MS, color="#c00", ls="--", lw=1)
    ax.text(BUDGET_MS, ax.get_ylim()[1] * 0.9, " budget", color="#c00", fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("latence prédite sur la carte (ms)"); ax.set_ylabel("paramètres")
    ax.set_title(f"{len(rows)} variantes de tcnn_ap, latence prédite sans entraînement")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=130)


def report(rows, front, picks, ref, path):
    def line(r):
        return (f"| `{r['name']}` | {r['w1']} / {r['w2']} | {r['depth']} | {r['k']} | {r['stages']} | "
                f"{r['pred_ms']:.2f} ms | {r['params']:,} | {r['macs']:,} |").replace(",", " ")
    head = ["| Variante | Largeurs | Profondeur | Noyau | Étages | Latence prédite | Paramètres | MACs |",
            "|---|---|---|---|---|---|---|---|"]
    L = ["# Phase 2 — Exploration des variantes de `tcnn_ap`", "",
         "*Généré par `explore_tcnn.py`. Ne pas modifier à la main : relancer le script.*", "",
         f"{len(rows)} variantes, construites avec des poids aléatoires et converties en int8 : "
         f"latence prédite par le modèle de coût, sans entraînement ni passage sur la carte. "
         f"{sum(r['in_budget'] for r in rows)} tiennent dans le budget de {BUDGET_MS:.0f} ms.", "",
         f"Référence : `tcnn_ap` est prédit à {ref['pred_ms']:.2f} ms (mesuré : 4,85 ms).", "",
         "![Exploration](explore.png)", "",
         "## Variantes proposées pour l'entraînement", "",
         "On part de `tcnn_ap` et on ne change qu'un paramètre à la fois. Après entraînement, on saura "
         "ce que chaque direction rapporte en précision pour chaque milliseconde ajoutée, et on pourra "
         "combiner les meilleures. Le modèle de coût ne dit rien de la précision : seul l'entraînement le dira.", "",
         "| Changement | " + head[0][2:], "|---" + head[1]]
    L += [f"| {r['change']} " + line(r) for r in picks]
    L += ["", "## Frontière (aucune variante plus rapide n'a plus de paramètres)", ""] + head + [line(r) for r in front]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
