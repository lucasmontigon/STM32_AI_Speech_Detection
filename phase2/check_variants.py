"""
PHASE 2 — Bilan des variantes entraînées par run_variants.sh :
  1. le modèle de coût avait-il bien prédit leur latence ? (prédit AVANT entraînement / mesuré)
  2. que rapporte chaque direction en précision, par milliseconde ajoutée ?

La décision se fait sur la VALIDATION. Le test n'est donné que pour information.
Référence : tcnn (3 graines) pour la précision, tcnn_ap pour la latence (mêmes poids, même précision).

Utilisation :  python check_variants.py   -> results/VARIANTES.md
"""
import csv, glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "..", "phase1", "phase1")
F_CPU = 180e6


def seeds(pattern):
    out = []
    for d in sorted(glob.glob(pattern)):
        m = json.load(open(os.path.join(d, "metrics.json")))
        if "test_acc_int8" in m:
            out.append(m)
    return out


def stats(ms, key):
    v = [m[key] * 100 for m in ms if key in m]
    return (np.mean(v), np.std(v), len(v)) if v else (float("nan"), float("nan"), 0)


def main():
    pred = {r["name"]: r for r in csv.DictReader(open(os.path.join(HERE, "results", "explore.csv")))}
    ref_acc = seeds(os.path.join(P1, "runs", "tcnn_s[0-9]"))
    ref_ap = json.load(open(os.path.join(P1, "runs_ap", "tcnn_ap_s0", "metrics.json")))
    ref_ms = ref_ap["board"]["cycles_avg"] / F_CPU * 1e3
    rv, _, _ = stats(ref_acc, "val_acc_float")

    rows = [("tcnn_ap (référence)", "tcnn_v_32_48_d2_k3_s2", ref_acc, ref_ms)]
    names = sorted({os.path.basename(d).rsplit("_s", 1)[0] for d in glob.glob(os.path.join(P1, "runs_v", "tcnn_v_*_s[0-9]"))})
    for n in names:
        ms = seeds(os.path.join(P1, "runs_v", f"{n}_s[0-9]"))
        b0 = os.path.join(P1, "runs_v", f"{n}_s0", "metrics.json")
        board = json.load(open(b0)).get("board", {}) if os.path.exists(b0) else {}
        rows.append((n, n, ms, board["cycles_avg"] / F_CPU * 1e3 if "cycles_avg" in board else float("nan")))

    L = ["# Phase 2 — Variantes de `tcnn_ap` : prédiction et résultats", "",
         "*Généré par `check_variants.py`.*", "",
         "| Variante | Graines | Validation float | Test int8 | Latence prédite | Mesurée | Écart | "
         "Gain de validation / ms ajoutée |", "|---|---|---|---|---|---|---|---|"]
    errs = []
    for label, key, ms, meas in rows:
        v, vs, n = stats(ms, "val_acc_float")
        t, ts, _ = stats(ms, "test_acc_int8")
        p = float(pred[key]["pred_ms"]) if key in pred else float("nan")
        e = (p / meas - 1) * 100 if np.isfinite(meas) else float("nan")
        if np.isfinite(e) and not label.startswith("tcnn_ap"):
            errs.append(abs(e))
        slope = (v - rv) / (meas - ref_ms) if np.isfinite(meas) and meas > ref_ms else float("nan")
        f = lambda x, d=2: "–" if not np.isfinite(x) else f"{x:.{d}f}".replace(".", ",")
        L.append(f"| `{label}` | {n} | {f(v)} ± {f(vs)} % | {f(t)} ± {f(ts)} % | {f(p)} ms | {f(meas)} ms | "
                 f"{'–' if not np.isfinite(e) else f'{e:+.1f} %'.replace('.', ',')} | {f(slope, 2)} pt/ms |")
    if errs:
        c = lambda x: f"{x:.1f}".replace(".", ",")
        L += ["", f"**Latence prédite avant entraînement : erreur moyenne {c(np.mean(errs))} % "
                  f"(max {c(np.max(errs))} %) sur {len(errs)} modèle(s) jamais mesuré(s).**"]
    L += ["", "Référence de précision : `tcnn` sur 3 graines (`tcnn_ap` a les mêmes poids). "
              "Une direction n'est intéressante que si son gain dépasse nettement l'écart-type entre graines."]
    out = os.path.join(HERE, "results", "VARIANTES.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L[4:]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
