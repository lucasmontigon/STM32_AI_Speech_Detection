"""
PHASE 2 — Modèle de coût : prédire les cycles d'un réseau int8 sur la carte sans l'y exécuter.

Idée : chaque couche coûte une somme de termes simples (par MAC, par valeur de sortie,
par position spatiale...), avec des coefficients propres à chaque TYPE de couche, parce que
CMSIS-NN utilise un noyau différent pour chacun. On ajuste ces coefficients sur les profils
mesurés en phase 1 (board_layers.csv), puis on vérifie qu'ils prédisent un modèle qu'ils
n'ont jamais vu (validation en laissant une architecture de côté).

Utilisation :
    python cost_model.py                       ajuste, valide, écrit results/
    python cost_model.py --predict m.tflite    prédit la latence d'un modèle (après ajustement)

Lit    : ../phase1/phase1/runs*/<run>/{model_int8.tflite, board_layers.csv, metrics.json}
Écrit  : results/cost_model.json   coefficients ajustés sur toutes les données
         results/layers.csv        une ligne par couche : caractéristiques, mesure, prédictions
         results/models.csv        une ligne par modèle : latence mesurée et prédite
         results/pred_vs_mes.png   graphique prédit / mesuré
         results/RESULTATS.md      rapport généré
"""
import argparse, csv, glob, json, os
import numpy as np
from scipy.optimize import nnls

F_CPU = 180e6
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNS = [os.path.join(HERE, "..", "phase1", "phase1", "runs", "*_s0"),
                os.path.join(HERE, "..", "phase1", "phase1", "runs_ap", "*_s0")]

# ---- Le modèle : pour chaque type de couche, les termes de coût, du plus important au moins important.
# Si un type a moins de couches différentes que de termes, on ne garde que les premiers termes.
FEATURES = {
    "conv":     ["macs", "outputs", "positions"],  # conv avec im2col : calcul + coût par sortie + préparation par position
    "conv_1x1": ["macs", "outputs"],               # noyau 1x1 dédié, sans im2col
    "dw":       ["macs", "outputs"],               # depthwise
    "fc":       ["macs", "outputs"],               # fully-connected
    "pool":     ["inputs", "outputs"],             # max / average pooling
    "mean":     ["inputs"],                        # MEAN (noyau générique)
    "softmax":  ["const"],
    "reshape":  ["const"],
}
# Type sans aucune donnée d'ajustement (cas de la validation) : on emprunte un modèle voisin
FALLBACK = {"conv_1x1": "conv", "dw": "conv"}

KIND_OF_OP = {"CONV_2D": "conv", "DEPTHWISE_CONV_2D": "dw", "FULLY_CONNECTED": "fc",
              "MAX_POOL_2D": "pool", "AVERAGE_POOL_2D": "pool", "MEAN": "mean",
              "SOFTMAX": "softmax", "RESHAPE": "reshape"}

# Formule de la version 1 (ajustée sur les 2 conv de la baseline), pour comparaison
V1 = {"macs": 1.75, "outputs": 171.0}


# ------------------------------------------------------------------ extraction des couches
def describe_layers(tflite_path):
    """Caractéristiques de chaque opération du modèle, lues dans le .tflite."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=tflite_path)
    shapes = {t["index"]: list(t["shape"]) for t in it.get_tensor_details()}
    layers = []
    for i, op in enumerate(it._get_ops_details()):
        name = op["op_name"]
        ins = [shapes[t] for t in op["inputs"] if t >= 0]
        out = shapes[op["outputs"][0]]
        n_out = int(np.prod(out))
        n_in = int(np.prod(ins[0])) if ins else 0
        f = {"index": i, "op": name, "kind": KIND_OF_OP.get(name, "other"), "macs": 0,
             "outputs": n_out, "inputs": n_in, "positions": 0, "const": 1, "desc": ""}
        if name == "CONV_2D":
            cout, kh, kw, cin = ins[1]
            f["positions"] = n_out // cout
            f["macs"] = n_out * kh * kw * cin
            f["kind"] = "conv_1x1" if kh == kw == 1 else "conv"
            f["desc"] = f"{kh}x{kw}, {cin}->{cout} ch"
        elif name == "DEPTHWISE_CONV_2D":
            _, kh, kw, c = ins[1]
            f["positions"] = n_out // c
            f["macs"] = n_out * kh * kw
            f["desc"] = f"dw {kh}x{kw}, {c} ch"
        elif name == "FULLY_CONNECTED":
            nout, nin = ins[1]
            f["macs"] = nout * nin
            f["desc"] = f"{nin}->{nout}"
        else:
            f["desc"] = "x".join(str(d) for d in out[1:])
        layers.append(f)
    return layers


def load_run(run_dir):
    metrics = json.load(open(os.path.join(run_dir, "metrics.json")))
    board = metrics.get("board", {})
    layers = describe_layers(os.path.join(run_dir, "model_int8.tflite"))
    with open(os.path.join(run_dir, "board_layers.csv")) as f:
        measured = list(csv.DictReader(f))
    if len(measured) != len(layers):
        raise SystemExit(f"{run_dir} : {len(measured)} couches mesurées, {len(layers)} dans le modèle")
    for l, m in zip(layers, measured):
        if m["op"] != l["op"] or int(m["macs"]) != l["macs"]:
            raise SystemExit(f"{run_dir} couche {l['index']} : mesure ({m['op']}, {m['macs']}) "
                             f"et modèle ({l['op']}, {l['macs']}) ne correspondent pas")
        l["cycles"] = int(m["cycles"])
    arch = metrics["arch"]
    return {"arch": arch, "family": arch[:-3] if arch.endswith("_ap") else arch,
            "layers": layers, "total": board["cycles_avg"], "overhead": board.get("overhead_cycles", 0)}


# ------------------------------------------------------------------ ajustement et prédiction
def unique_points(runs, kind):
    """Couches de ce type, une seule fois par forme (les blocs répétés et les modèles qui partagent
    des couches ne doivent pas compter plusieurs fois), cycles moyennés."""
    pts = {}
    for r in runs:
        for l in r["layers"]:
            if l["kind"] == kind:
                key = tuple(l[k] for k in ("macs", "outputs", "inputs", "positions"))
                pts.setdefault(key, (l, []))[1].append(l["cycles"])
    return [(l, float(np.mean(c))) for l, c in pts.values()]


def fit(runs):
    """Coefficients >= 0 par type de couche, en minimisant l'erreur RELATIVE (une petite couche
    compte autant qu'une grosse)."""
    model = {"kinds": {}, "overhead": float(np.mean([r["overhead"] for r in runs]))}
    for kind, feats in FEATURES.items():
        pts = unique_points(runs, kind)
        if not pts:
            continue
        feats = feats[:len(pts)]
        A = np.array([[l[f] for f in feats] for l, _ in pts], float)
        y = np.array([c for _, c in pts])
        coef, _ = nnls(A / y[:, None], np.ones(len(y)))
        model["kinds"][kind] = {"features": feats, "coef": [float(c) for c in coef], "n_points": len(pts)}
    return model


def predict_layer(model, l):
    kind = l["kind"]
    if kind not in model["kinds"]:
        kind = FALLBACK.get(kind)
        if kind not in model["kinds"]:
            return float("nan")
    m = model["kinds"][kind]
    return float(sum(c * l[f] for f, c in zip(m["features"], m["coef"])))


def predict_total(model, layers):
    return sum(predict_layer(model, l) for l in layers) + model["overhead"]


def predict_tflite(model, tflite_path):
    """Latence prédite (ms) et détail par couche d'un modèle int8 jamais exécuté sur la carte."""
    layers = describe_layers(tflite_path)
    for l in layers:
        l["pred"] = predict_layer(model, l)
    total = sum(l["pred"] for l in layers) + model["overhead"]
    return total / F_CPU * 1e3, layers


# ------------------------------------------------------------------ programme principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="dossiers de runs (motifs glob acceptés)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--predict", help="modèle .tflite dont prédire la latence")
    args = ap.parse_args()

    if args.predict:
        model = json.load(open(os.path.join(args.out, "cost_model.json")))
        ms, layers = predict_tflite(model, args.predict)
        for l in layers:
            print(f"  {l['index']:2d} {l['op']:<18s} {l['desc']:<18s} {l['pred']:>11,.0f} cycles")
        print(f"latence prédite : {ms:.2f} ms")
        return

    dirs = sorted({d for p in (args.runs or DEFAULT_RUNS) for d in glob.glob(p)
                   if os.path.exists(os.path.join(d, "board_layers.csv"))})
    if not dirs:
        raise SystemExit("aucun run mesuré trouvé (board_layers.csv)")
    runs = [load_run(d) for d in dirs]
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(runs)} modèles mesurés : {', '.join(r['arch'] for r in runs)}")

    # 1. Ajustement sur toutes les données
    full = fit(runs)
    json.dump(full, open(os.path.join(args.out, "cost_model.json"), "w"), indent=2)

    # 2. Validation : chaque famille d'architectures est prédite par un modèle ajusté sans elle
    families = sorted({r["family"] for r in runs})
    loao = {}
    for fam in families:
        m = fit([r for r in runs if r["family"] != fam])
        for r in runs:
            if r["family"] == fam:
                for l in r["layers"]:
                    l["pred_loao"] = predict_layer(m, l)
                loao[r["arch"]] = predict_total(m, r["layers"])

    rows_m, rows_l = [], []
    for r in runs:
        for l in r["layers"]:
            l["pred_full"] = predict_layer(full, l)
            l["pred_v1"] = (V1["macs"] * l["macs"] + V1["outputs"] * l["outputs"]
                            if l["kind"] in ("conv", "conv_1x1", "dw") else float("nan"))
            rows_l.append({"arch": r["arch"], **{k: l[k] for k in ("index", "op", "kind", "desc", "macs",
                           "outputs", "inputs", "positions", "cycles", "pred_full", "pred_loao", "pred_v1")}})
        rows_m.append({"arch": r["arch"], "cycles": r["total"], "pred_full": predict_total(full, r["layers"]),
                       "pred_loao": loao[r["arch"]]})

    with open(os.path.join(args.out, "layers.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_l[0])); w.writeheader(); w.writerows(rows_l)
    with open(os.path.join(args.out, "models.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_m[0])); w.writeheader(); w.writerows(rows_m)

    plot(rows_m, rows_l, os.path.join(args.out, "pred_vs_mes.png"))
    report(full, rows_m, rows_l, os.path.join(args.out, "RESULTATS.md"))

    print("\nLatence par modèle (validation : modèle ajusté sans la famille prédite)")
    for r in rows_m:
        e = (r["pred_loao"] / r["cycles"] - 1) * 100
        print(f"  {r['arch']:<12s} mesuré {r['cycles'] / F_CPU * 1e3:6.2f} ms   "
              f"prédit {r['pred_loao'] / F_CPU * 1e3:6.2f} ms   ({e:+.1f} %)")
    errs = [abs(r["pred_loao"] / r["cycles"] - 1) for r in rows_m]
    print(f"erreur absolue moyenne : {np.mean(errs) * 100:.1f} %, max {np.max(errs) * 100:.1f} %")
    print(f"-> {args.out}/")


def rel_err(rows, key):
    e = [abs(r[key] / r["cycles"] - 1) for r in rows if np.isfinite(r[key])]
    return (np.mean(e) * 100, np.max(e) * 100, len(e)) if e else (float("nan"),) * 2 + (0,)


def plot(rows_m, rows_l, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
    ax.set_xlabel("latence mesurée (ms)"); ax.set_ylabel("latence prédite (ms)")
    ax.set_title("Modèles entiers, chacun prédit sans l'avoir vu")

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
    ax.set_xlabel("cycles mesurés"); ax.set_ylabel("cycles prédits")
    ax.set_title("Couches (même validation)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def fr(x, d=1):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def report(full, rows_m, rows_l, path):
    L = ["# Phase 2 — Modèle de coût : résultats", "",
         "*Généré par `cost_model.py`. Ne pas modifier à la main : relancer le script.*", "",
         "## Latence des modèles entiers", "",
         "Validation : chaque modèle est prédit par des coefficients ajustés **sans** lui "
         "(ni les modèles de sa famille, comme `tcnn` et `tcnn_ap`).", "",
         "| Modèle | Mesuré | Prédit (validation) | Écart | Prédit (toutes données) |", "|---|---|---|---|---|"]
    for r in rows_m:
        L.append(f"| `{r['arch']}` | {fr(r['cycles'] / F_CPU * 1e3, 2)} ms | {fr(r['pred_loao'] / F_CPU * 1e3, 2)} ms "
                 f"| {(r['pred_loao'] / r['cycles'] - 1) * 100:+.1f} % | {fr(r['pred_full'] / F_CPU * 1e3, 2)} ms |")
    m, mx, _ = rel_err(rows_m, "pred_loao")
    L += ["", f"**Erreur absolue moyenne : {fr(m)} %** (max {fr(mx)} %).", "",
          "![Prédit / mesuré](pred_vs_mes.png)", "",
          "## Erreur par type de couche", "",
          "| Type | Couches | Formule v1 (baseline) | Validation | Toutes données |", "|---|---|---|---|---|"]
    for kind in FEATURES:
        rows = [l for l in rows_l if l["kind"] == kind]
        if not rows:
            continue
        v1 = rel_err(rows, "pred_v1"); lo = rel_err(rows, "pred_loao"); fu = rel_err(rows, "pred_full")
        cell = lambda t: "–" if not t[2] else f"{fr(t[0])} % (max {fr(t[1], 0)} %)"
        L.append(f"| `{kind}` | {len(rows)} | {cell(v1)} | {cell(lo)} | {cell(fu)} |")
    L += ["", "## Coefficients (ajustés sur toutes les données)", "",
          "| Type | Formes différentes | Cycles = |", "|---|---|---|"]
    for kind, m in full["kinds"].items():
        terms = " + ".join(f"{fr(c, 2)} × {f}" if f != "const" else fr(c, 0) for f, c in zip(m["features"], m["coef"]))
        L.append(f"| `{kind}` | {m['n_points']} | {terms} |")
    L += ["", f"Plus un surcoût fixe de l'interpréteur : {fr(full['overhead'], 0)} cycles par inférence.", ""]
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
