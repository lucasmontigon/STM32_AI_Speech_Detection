"""
PHASE 1 — Génère RESULTATS.md à partir des mesures réelles (aucun chiffre écrit à la main).

Lit : runs/*/metrics.json, runs/*/board_layers.csv, features_v1_meta.json
Lance summarize.py (resultats.csv, pareto.png) puis écrit RESULTATS.md.

Utilisation (depuis phase1/) :
    python make_report.py
"""
import csv, glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
from summarize import load_runs, aggregate, pareto, decide, BUDGET_MS   # noqa: E402

# Modèle de coût tiré du profil de la baseline (README principal, section 6) :
# cycles ≈ A x MACs + B x valeurs de sortie. Ici, simple aperçu : la validation complète est la phase 2.
COST_A, COST_B = 1.75, 171.0
CONV_OPS = {"CONV_2D", "DEPTHWISE_CONV_2D"}


def fr(x, d=1):
    """Nombre au format français : 12 345,6"""
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s


def names(items):
    """Liste de noms d'architectures en `code`, séparés par des virgules."""
    return ", ".join("`" + (i["arch"] if isinstance(i, dict) else i) + "`" for i in items)


def spread(r):
    """« ± écart-type », ou le nombre de graines s'il n'y en a qu'une."""
    return f"± {fr(r['acc_int8_std'], 2)}" if r["seeds"] > 1 else "(1 graine)"


def pct(x, d=2):
    return fr(x, d) + " %"


def output_sizes(tflite_path):
    """Nombre de valeurs de sortie de chaque couche, dans l'ordre d'exécution."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=tflite_path,
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    shapes = {t["index"]: t["shape"] for t in it.get_tensor_details()}
    return [int(np.prod(shapes[op["outputs"][0]])) for op in it._get_ops_details()]


def read_layers(run_dir):
    p = os.path.join(run_dir, "board_layers.csv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return [{**r, "macs": int(r["macs"]), "cycles": int(r["cycles"])} for r in csv.DictReader(f)]


def main():
    subprocess.run([sys.executable, "summarize.py"], check=True)

    runs = load_runs("runs")
    rows = aggregate(runs)
    front = pareto(rows)
    choice, close = decide(rows)
    by_arch = {}
    for m in runs:
        by_arch.setdefault(m["arch"], []).append(m)
    meta = json.load(open("features_v1_meta.json")) if os.path.exists("features_v1_meta.json") else {}
    classes = meta.get("classes") or list(runs[0]["test_recall_int8"])
    tflm = next((m["board"].get("tflm_version") for m in runs if m.get("board", {}).get("tflm_version")), None)

    L = []
    w = L.append
    w("# Phase 1 — Résultats")
    w("")
    w(f"*Généré automatiquement par `make_report.py` le {time.strftime('%d/%m/%Y à %H:%M')}, "
      "à partir des mesures de `runs/`. Ne pas modifier à la main : relancer le script.*")
    w("")
    w("Protocole : voir [PROTOCOLE.md](PROTOCOLE.md). Présentation de la phase : [README.md](README.md).")
    w("")

    # ------------------------------------------------------------------ conditions
    w("## Conditions")
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| Tâche | {len(classes)} classes : {', '.join(f'`{c}`' for c in classes)} |")
    if meta:
        c = meta["counts"]
        w(f"| Découpage | par locuteur ({meta['split']}) |")
        w(f"| Exemples | entraînement {c['train']['total (avec augmentation)']} (avec la copie augmentée), "
          f"validation {c['val']['total (avec augmentation)']}, test {c['test']['total (avec augmentation)']} |")
    w(f"| Runs | {len(runs)} ({len(by_arch)} architectures) |")
    w(f"| Budget | ≤ {fr(BUDGET_MS, 0)} ms, arène ≤ 40 Ko, modèle ≤ 256 Ko |")
    w("| Carte | NUCLEO-F446RE, Cortex-M4 à 180 MHz, TensorFlow Lite Micro + CMSIS-NN |")
    if tflm:
        w(f"| Version TFLM | `{tflm[:12]}` |")
    w("")

    # ------------------------------------------------------------------ décision
    w("## Décision")
    w("")
    if choice:
        w(f"**Modèle retenu : `{choice['arch']}`** — précision int8 {pct(choice['acc_int8_mean'])} "
          f"{spread(choice)}, latence {fr(choice['latency_ms'], 2)} ms sur la carte.")
        w("")
        best = max((r for r in rows if r["within_budget"]), key=lambda r: r["acc_int8_mean"])
        if best is choice:
            w("C'est le modèle le plus précis dans le budget.")
        else:
            w(f"Le plus précis dans le budget est `{best['arch']}` ({pct(best['acc_int8_mean'])} "
              f"{spread(best)}) ; `{choice['arch']}` est à moins d'un écart-type de lui "
              f"et plus rapide, il est donc retenu selon la règle du protocole.")
        if len(close) > 1:
            w(f"Modèles statistiquement à égalité avec le plus précis : {names(close)}.")
    else:
        w("Aucun modèle mesuré dans le budget pour l'instant.")
    w("")
    w(f"- Frontière de Pareto : {names(front) or '–'}")
    over = [r["arch"] for r in rows if r["within_budget"] is False]
    todo = [r["arch"] for r in rows if r["within_budget"] is None]
    w(f"- Hors budget : {names(over) or 'aucun'}")
    if todo:
        w(f"- **Pas encore mesurés sur la carte** (absents de la décision) : {names(todo)}")
    incomplete = [a for a, ms in by_arch.items() if len(ms) < 3]
    if incomplete:
        detail = ", ".join("`" + a + "` (" + str(len(by_arch[a])) + ")" for a in incomplete)
        w(f"- **Moins de 3 graines** : {detail}")
    w("")
    if os.path.exists("pareto.png"):
        w("![Précision et latence des architectures](pareto.png)")
        w("")

    # ------------------------------------------------------------------ tableau principal
    w("## Comparaison des architectures")
    w("")
    w("Précision : jeu de test, moyenne ± écart-type sur les graines. Mesures sur carte : graine 0.")
    w("")
    w("| Architecture | Paramètres | MACs | Modèle int8 | Précision float32 | Précision int8 | Latence | Cycles / MAC | Arène | Budget |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lat = f"{fr(r['latency_ms'], 2)} ms" if r["latency_ms"] is not None else "–"
        cpm = fr(r["cycles"] / r["macs"], 2) if r["cycles"] and r["macs"] else "–"
        arena = f"{fr(r['arena_bytes'] / 1024)} Ko" if r["arena_bytes"] else "–"
        bud = "–" if r["within_budget"] is None else ("oui" if r["within_budget"] else "**non**")
        name = f"**`{r['arch']}`**" if r is choice else f"`{r['arch']}`"
        w(f"| {name} | {fr(r['params'], 0)} | {fr(r['macs'], 0) if r['macs'] else '–'} "
          f"| {fr(r['model_bytes'] / 1024)} Ko | {pct(r['acc_float_mean'])} "
          f"| {pct(r['acc_int8_mean'])} {spread(r)} | {lat} | {cpm} | {arena} | {bud} |")
    w("")

    # ------------------------------------------------------------------ détail des graines
    w("## Détail par graine")
    w("")
    w("| Run | Validation (float) | Test float32 | Test int8 | Écart int8 | Époques (meilleure) |")
    w("|---|---|---|---|---|---|")
    for m in sorted(runs, key=lambda m: (m["arch"], m["seed"])):
        d = (m["test_acc_int8"] - m["test_acc_float"]) * 100
        w(f"| `{m['arch']}_s{m['seed']}` | {pct(m['val_acc_float'] * 100)} | {pct(m['test_acc_float'] * 100)} "
          f"| {pct(m['test_acc_int8'] * 100)} | {'+' if d >= 0 else ''}{fr(d, 2)} pt "
          f"| {m['epochs_run']} ({m['best_epoch']}) |")
    w("")

    # ------------------------------------------------------------------ précision par classe
    w("## Rappel par classe (int8, moyenne sur les graines)")
    w("")
    archs = [r["arch"] for r in rows]
    w("| Classe | " + " | ".join("`" + a + "`" for a in archs) + " |")
    w("|---|" + "---|" * len(archs))
    for c in classes:
        vals = []
        for a in archs:
            v = [m["test_recall_int8"].get(c) for m in by_arch[a] if m["test_recall_int8"].get(c) is not None]
            vals.append(pct(np.mean(v) * 100, 1) if v else "–")
        w(f"| `{c}` | " + " | ".join(vals) + " |")
    w("")
    if choice and os.path.exists(f"runs/{choice['arch']}_s0/confusion_matrix_int8.png"):
        w("Matrice de confusion du modèle retenu (graine 0, int8) :")
        w("")
        w(f"![Matrice de confusion {choice['arch']}](runs/{choice['arch']}_s0/confusion_matrix_int8.png)")
        w("")

    # ------------------------------------------------------------------ profils par couche
    w("## Profils par couche sur la carte")
    w("")
    w("Moyenne sur 20 inférences, graine 0. La dernière colonne est l'aperçu du modèle de coût issu de "
      f"la baseline (cycles ≈ {fr(COST_A, 2)} × MACs + {fr(COST_B, 0)} × sorties), appliqué aux "
      "convolutions ; sa validation complète est l'objet de la phase 2.")
    w("")
    errors = []
    for r in rows:
        layers = read_layers(f"runs/{r['arch']}_s0")
        if not layers:
            continue
        tfl = f"runs/{r['arch']}_s0/model_int8.tflite"
        outs = output_sizes(tfl) if os.path.exists(tfl) else [None] * len(layers)
        total = sum(l["cycles"] for l in layers)
        w(f"### `{r['arch']}`")
        w("")
        w("| # | Couche | Forme | MACs | Sorties | Cycles | Part | Cycles / MAC | Prédiction (écart) |")
        w("|---|---|---|---|---|---|---|---|---|")
        for l, n_out in zip(layers, outs):
            cpm = fr(l["cycles"] / l["macs"], 2) if l["macs"] else "–"
            pred = "–"
            if l["op"] in CONV_OPS and n_out:
                p = COST_A * l["macs"] + COST_B * n_out
                e = (p - l["cycles"]) / l["cycles"] * 100
                errors.append((r["arch"], l["op"], e))
                pred = f"{fr(p, 0)} ({'+' if e >= 0 else ''}{fr(e, 0)} %)"
            w(f"| {l['index']} | {l['op']} | {l['desc']} | {fr(l['macs'], 0) if l['macs'] else '–'} "
              f"| {fr(n_out, 0) if n_out else '–'} | {fr(l['cycles'], 0)} "
              f"| {pct(l['cycles'] / total * 100, 1)} | {cpm} | {pred} |")
        w("")
    if errors:
        for op in sorted({o for _, o, _ in errors}):
            e = np.array([x for _, o, x in errors if o == op])
            w(f"- Aperçu du modèle de coût, couches {op} : écart absolu moyen {fr(np.abs(e).mean(), 0)} %, "
              f"de {fr(e.min(), 0)} % à {'+' if e.max() >= 0 else ''}{fr(e.max(), 0)} % ({len(e)} couches).")
        w("")
    else:
        w("*Aucun profil par couche disponible : lancer `bench_all.sh`.*")
        w("")

    open("RESULTATS.md", "w").write("\n".join(L) + "\n")
    print(f"-> {os.path.join(HERE, 'RESULTATS.md')}")


if __name__ == "__main__":
    main()