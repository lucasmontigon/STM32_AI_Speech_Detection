"""
PHASE 1 — Synthèse de tous les runs : tableaux CSV, graphique précision / latence, choix du modèle.

Utilisation :
    python summarize.py
Sorties :
    resultats_runs.csv   une ligne par run (architecture x graine)
    resultats.csv        une ligne par architecture (moyenne ± écart-type sur les graines)
    pareto.png           précision int8 en fonction de la latence mesurée sur la carte
"""
import argparse, csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGET_MS = 20.0

INK, MUTED, GRID, SURFACE = "#1f2328", "#59636e", "#e6e9ed", "#ffffff"
ACCENT, OTHER, OUT = "#3b78d8", "#9aa4b0", "#c9cfd6"


def load_runs(runs_dir):
    runs = []
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "metrics.json"))):
        m = json.load(open(p))
        if "test_acc_int8" in m:
            runs.append(m)
        else:
            print(f"   (ignoré, pas encore quantifié : {os.path.dirname(p)})")
    return runs


def aggregate(runs):
    archs = {}
    for m in runs:
        archs.setdefault(m["arch"], []).append(m)
    rows = []
    for arch, ms in archs.items():
        acc_q = np.array([m["test_acc_int8"] for m in ms]) * 100
        acc_f = np.array([m["test_acc_float"] for m in ms]) * 100
        boards = [m["board"] for m in sorted(ms, key=lambda m: m["seed"])
                  if "board" in m and m["board"].get("valid")]
        b = boards[0] if boards else {}
        rows.append({
            "arch": arch, "seeds": len(ms),
            "acc_int8_mean": acc_q.mean(), "acc_int8_std": acc_q.std(ddof=1) if len(ms) > 1 else 0.0,
            "acc_float_mean": acc_f.mean(),
            "params": ms[0]["params"], "macs": ms[0].get("macs"),
            "model_bytes": ms[0]["tflite_int8_bytes"],
            "latency_ms": b.get("latency_ms"), "cycles": b.get("cycles_avg"),
            "arena_bytes": b.get("arena_used_bytes"), "fw_flash_bytes": b.get("flash_bytes"),
            "within_budget": b.get("within_budget"),
        })
    return sorted(rows, key=lambda r: (r["latency_ms"] is None, r["latency_ms"] or 0))


def pareto(rows):
    """Modèles mesurés et dans le budget, qu'aucun autre ne bat à la fois en précision et en latence."""
    ok = [r for r in rows if r["within_budget"]]
    front = []
    for r in ok:
        dominated = any(o is not r and o["acc_int8_mean"] >= r["acc_int8_mean"]
                        and o["latency_ms"] <= r["latency_ms"]
                        and (o["acc_int8_mean"] > r["acc_int8_mean"] or o["latency_ms"] < r["latency_ms"])
                        for o in ok)
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda r: r["latency_ms"])


def decide(rows):
    """Règle fixée avant les mesures : le plus précis dans le budget ; si un autre est à moins
    d'un écart-type du meilleur, on prend le plus rapide de ceux-là."""
    ok = [r for r in rows if r["within_budget"]]
    if not ok:
        return None, []
    best = max(ok, key=lambda r: r["acc_int8_mean"])
    close = [r for r in ok if best["acc_int8_mean"] - r["acc_int8_mean"] <= best["acc_int8_std"]]
    return min(close, key=lambda r: r["latency_ms"]), close


def plot(rows, front, choice, out):
    pts = [r for r in rows if r["latency_ms"] is not None]
    if not pts:
        print("   pas encore de mesure sur carte : graphique non tracé")
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.4), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xmax = max(max(r["latency_ms"] for r in pts) * 1.15, BUDGET_MS * 1.3)
    ax.axvspan(BUDGET_MS, xmax, color="#f3f4f6", zorder=0)
    ax.axvline(BUDGET_MS, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(BUDGET_MS, 1.01, f" budget {BUDGET_MS:.0f} ms", transform=ax.get_xaxis_transform(),
            color=MUTED, fontsize=9, va="bottom")
    if len(front) > 1:
        ax.plot([r["latency_ms"] for r in front], [r["acc_int8_mean"] for r in front],
                color=ACCENT, lw=1.5, zorder=2, label="frontière de Pareto")
    for r in pts:
        on_front = r in front
        color = ACCENT if on_front else (OTHER if r["within_budget"] else OUT)
        ax.errorbar(r["latency_ms"], r["acc_int8_mean"], yerr=r["acc_int8_std"], fmt="o",
                    ms=9 if r is choice else 7, color=color, mec=SURFACE, mew=1.5,
                    ecolor=color, elinewidth=1.2, capsize=3, zorder=3)
        label = r["arch"] + ("  ← choix" if r is choice else "")
        ax.annotate(label, (r["latency_ms"], r["acc_int8_mean"]), xytext=(8, 6),
                    textcoords="offset points", fontsize=9.5,
                    color=INK if (on_front or r is choice) else MUTED,
                    fontweight="bold" if r is choice else "normal")
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Latence d'une inférence sur STM32F446RE (ms, 180 MHz)", color=MUTED, fontsize=10)
    ax.set_ylabel("Précision test int8 (%, moyenne ± écart-type)", color=MUTED, fontsize=10)
    ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle("Phase 1 — précision et latence des architectures", x=0.07, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    if len(front) > 1:
        ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"   -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit("aucun run quantifié trouvé")
    run_fields = ["arch", "seed", "params", "macs", "test_acc_float", "test_acc_int8",
                  "tflite_int8_bytes", "best_epoch", "train_seconds"]
    with open("resultats_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(run_fields + ["latency_ms", "arena_used_bytes", "flash_bytes", "valid", "within_budget"])
        for m in runs:
            b = m.get("board", {})
            w.writerow([m.get(k) for k in run_fields] +
                       [b.get(k) for k in ("latency_ms", "arena_used_bytes", "flash_bytes", "valid",
                                           "within_budget")])

    rows = aggregate(runs)
    with open("resultats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    front = pareto(rows)
    choice, close = decide(rows)

    fmt = lambda v, f="{}": "–" if v is None else f.format(v)
    print("\n| architecture | graines | précision int8 | params | MACs | latence | arène | budget |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arch']} | {r['seeds']} | {r['acc_int8_mean']:.2f} ± {r['acc_int8_std']:.2f} % "
              f"| {r['params']} | {fmt(r['macs'])} | {fmt(r['latency_ms'], '{:.2f} ms')} "
              f"| {fmt(r['arena_bytes'] and r['arena_bytes'] / 1024, '{:.1f} Ko')} "
              f"| {'–' if r['within_budget'] is None else ('oui' if r['within_budget'] else 'NON')} |")
    print("\nfrontière de Pareto :", ", ".join(r["arch"] for r in front) or "–")
    if choice:
        print(f"choix selon la règle : {choice['arch']}  "
              f"({choice['acc_int8_mean']:.2f} % en {choice['latency_ms']:.2f} ms)")
    plot(rows, front, choice, "pareto.png")
    print("   -> resultats.csv, resultats_runs.csv")


if __name__ == "__main__":
    main()
