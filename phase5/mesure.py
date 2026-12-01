#!/usr/bin/env python3
"""
Phase 5 — Mesure de la détection en temps réel sur la carte (firmware make APP=stream).

Le script enregistre TOUTES les décisions de la carte (ligne "DBG <mot> <score>", toutes les
100 ms), puis rejoue sur PC la règle de détection du firmware (seuil, mot répété ignoré 1 s,
autre mot accepté après 300 ms) pour chaque seuil. Une session de mots et une session de bruit
suffisent donc pour tracer la courbe complète « taux de détection / fausses alarmes par heure ».

    python mesure.py mots  --nom avant               # 10 mots-clés x 5, dans le désordre
    python mesure.py bruit --nom avant --minutes 10  # conversation / télé à côté, sans dire de mot-clé
    python mesure.py rapport avant                   # tableau par seuil + courbe (mesures/avant.png)
    python mesure.py rapport avant apres             # comparaison avant / après fine-tuning

Les enregistrements vont dans phase5/mesures/<nom>_<mots|bruit>_<date>.json.
"""
import argparse
import glob
import json
import os
import random
import sys
import threading
import time

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
NOT_KEYWORDS = {"silence", "unknown"}

# Règle du firmware (nucleo-kws/main_stream.cc) : à garder identique
REFRACT_SAME = 10     # même mot ignoré pendant 10 décisions (1 s)
REFRACT_OTHER = 3     # autre mot accepté après 3 décisions (300 ms)

WINDOW_S = 3.0        # après l'affichage d'un mot, on attend sa détection pendant 3 s
PAUSE_S = 0.8         # puis courte pause avant le mot suivant
THRESHOLDS = list(range(50, 100, 5))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "mesures")

GREEN, RED, GRAY, BOLD, RESET = "\033[1;32m", "\033[1;31m", "\033[0;90m", "\033[1m", "\033[0m"


# ----------------------------------------------------------------------------- simulation

def simulate(decisions, thr):
    """Rejoue la règle du firmware sur la liste [(t, mot, score), ...] -> [(t, mot, score)] détectés."""
    out, last, since = [], None, 1000
    for t, word, pct in decisions:
        if since < 1000:
            since += 1
        blocked = since <= (REFRACT_SAME if word == last else REFRACT_OTHER)
        if not blocked and word not in NOT_KEYWORDS and pct >= thr:
            out.append((t, word, pct))
            last, since = word, 0
    return out


def score_words(session, thr):
    """Pour une session de mots : (bons, mauvais mot, ratés, détail par mot) au seuil thr."""
    dets = simulate(session["decisions"], thr)
    good = wrong = miss = 0
    per_word = {w: [0, 0] for w in KEYWORDS}          # [détectés correctement, total]
    for t0, target in session["prompts"]:
        hit = next((d for d in dets if t0 < d[0] <= t0 + session["window"]), None)
        per_word[target][1] += 1
        if hit is None:
            miss += 1
        elif hit[1] == target:
            good += 1
            per_word[target][0] += 1
        else:
            wrong += 1
    return good, wrong, miss, per_word


def false_alarms(session, thr):
    """Pour une session de bruit : nombre de détections et durée en heures."""
    hours = session["duration"] / 3600.0
    return len(simulate(session["decisions"], thr)), hours


# ----------------------------------------------------------------------------- liaison série

class Board:
    """Lit la carte en tâche de fond et range les lignes avec l'heure de réception."""

    def __init__(self, port, baud):
        import serial
        try:
            self.ser = serial.Serial(port, baud, timeout=0.2)
        except serial.SerialException as e:
            sys.exit(f"Impossible d'ouvrir {port} : {e}")
        self.decisions, self.kws, self.threshold, self.late = [], [], None, 0
        self.verbose = None
        self.t0 = time.time()
        self._stop = False
        self._th = threading.Thread(target=self._read, daemon=True)
        self._th.start()

    def now(self):
        return time.time() - self.t0

    def _read(self):
        while not self._stop:
            raw = self.ser.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="replace").strip()
            t = self.now()
            parts = line.split()
            if line.startswith("DBG ") and len(parts) == 3:
                self.decisions.append((t, parts[1], int(parts[2])))
            elif line.startswith("KWS ") and len(parts) == 3:
                self.kws.append((t, parts[1], int(parts[2])))
            elif line.startswith("LIVE"):
                for p in parts:
                    key, _, val = p.partition("=")      # firmware en anglais (thr=, late=) ou ancien (seuil=, retards=)
                    if key in ("thr", "seuil"):
                        self.threshold = int(val)
                    elif key in ("late", "retards"):
                        self.late = int(val)
            elif line.startswith(("show decisions", "affichage des decisions")):
                self.verbose = line.split()[-1] in ("on", "oui")
            elif line.startswith(("ERROR", "ERREUR")):
                print(f"{RED}carte : {line}{RESET}")

    def start_decisions(self):
        """Active l'envoi des décisions (commande 'v', qui bascule oui/non)."""
        for _ in range(3):
            self.verbose = None
            self.ser.write(b"v")
            t = time.time()
            while self.verbose is None and time.time() - t < 2:
                time.sleep(0.05)
            if self.verbose:
                break
        if not self.verbose:
            sys.exit("La carte ne répond pas à 'v' : est-ce bien le firmware make APP=stream ?")
        t = time.time()                                  # attendre une ligne LIVE (seuil courant)
        while self.threshold is None and time.time() - t < 2.5:
            time.sleep(0.05)

    def close(self):
        if self.verbose:
            self.ser.write(b"v")                         # remet la carte comme avant
            time.sleep(0.2)
        self._stop = True
        self._th.join(timeout=1)
        self.ser.close()


def save(kind, name, data):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}_{kind}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(data, f)
    print(f"\nEnregistré : {os.path.relpath(path)}")


# ----------------------------------------------------------------------------- modes

def run_words(args):
    words = args.mots or KEYWORDS
    order = [w for w in words for _ in range(args.repeter)]
    random.shuffle(order)
    board = Board(args.port, args.baud)
    board.start_decisions()
    print(f"\n{BOLD}Session de mots{RESET} : {len(order)} mots, un toutes les {WINDOW_S + PAUSE_S:.1f} s. "
          f"Seuil de la carte : {board.threshold} %.")
    print("Dis chaque mot affiché, normalement, à la distance habituelle du micro.")
    input("Entrée pour commencer...")
    print("3..."); time.sleep(1); print("2..."); time.sleep(1); print("1..."); time.sleep(1)

    prompts = []
    try:
        for i, w in enumerate(order, 1):
            t0 = board.now()
            prompts.append((t0, w))
            print(f"[{i:2d}/{len(order)}]  {BOLD}{w.upper():6s}{RESET}", end="", flush=True)
            time.sleep(WINDOW_S)
            got = [k for k in board.kws if t0 < k[0] <= t0 + WINDOW_S]
            if not got:
                print(f"   {RED}rien{RESET}")
            elif got[0][1] == w:
                print(f"   {GREEN}{got[0][1]} ({got[0][2]} %){RESET}")
            else:
                print(f"   {RED}{got[0][1]} ({got[0][2]} %){RESET}")
            time.sleep(PAUSE_S)
    except KeyboardInterrupt:
        print("\nInterrompu : on garde les mots déjà dits.")
    duration = board.now()
    board.close()

    session = {"type": "mots", "nom": args.nom, "date": time.strftime("%Y-%m-%d %H:%M"),
               "seuil_carte": board.threshold, "retards": board.late, "window": WINDOW_S,
               "duration": duration, "prompts": prompts, "decisions": board.decisions, "kws": board.kws}
    if board.threshold is not None:
        g, wr, m, _ = score_words(session, board.threshold)
        print(f"\nAu seuil de la carte ({board.threshold} %) : {g}/{len(prompts)} bons, "
              f"{wr} mauvais mot, {m} ratés.")
    if board.late:
        print(f"{RED}Attention : {board.late} retards signalés par la carte.{RESET}")
    save("mots", args.nom, session)


def run_noise(args):
    board = Board(args.port, args.baud)
    board.start_decisions()
    total = args.minutes * 60
    print(f"\n{BOLD}Session de bruit{RESET} : {args.minutes} min. Seuil de la carte : {board.threshold} %.")
    print("Lance une conversation, une vidéo ou la télé à côté du micro, sans dire exprès de mot-clé.")
    print("Ctrl+C pour arrêter plus tôt (on garde ce qui a été enregistré).")
    input("Entrée pour commencer...")
    t0 = board.now()
    seen = 0
    try:
        while board.now() - t0 < total:
            time.sleep(0.5)
            while seen < len(board.kws):
                t, w, p = board.kws[seen]
                seen += 1
                if t >= t0:
                    print(f"\r   [{(t - t0) / 60:5.1f} min]  fausse alarme : {RED}{w} ({p} %){RESET}      ")
            left = total - (board.now() - t0)
            print(f"\r{GRAY}  reste {int(left) // 60:2d}:{int(left) % 60:02d}{RESET}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    print()
    duration = board.now() - t0
    board.close()

    decisions = [d for d in board.decisions if d[0] >= t0]
    session = {"type": "bruit", "nom": args.nom, "date": time.strftime("%Y-%m-%d %H:%M"),
               "seuil_carte": board.threshold, "retards": board.late, "description": args.description,
               "duration": duration, "decisions": decisions, "kws": [k for k in board.kws if k[0] >= t0]}
    if board.threshold is not None:
        n, h = false_alarms(session, board.threshold)
        print(f"Au seuil de la carte ({board.threshold} %) : {n} fausses alarmes en {duration / 60:.1f} min "
              f"= {n / h:.0f} par heure.")
    save("bruit", args.nom, session)


def load(name, kind):
    files = sorted(glob.glob(os.path.join(OUT_DIR, f"{name}_{kind}_*.json")))
    sessions = []
    for f in files:
        with open(f) as fh:
            sessions.append(json.load(fh))
    return sessions


def run_report(args):
    curves = {}
    for name in args.noms:
        words, noise = load(name, "mots"), load(name, "bruit")
        if not words and not noise:
            sys.exit(f"Aucune mesure '{name}' dans {os.path.relpath(OUT_DIR)}/")
        n_prompts = sum(len(s["prompts"]) for s in words)
        hours = sum(s["duration"] for s in noise) / 3600.0
        print(f"\n{BOLD}=== {name} ==={RESET}  {len(words)} session(s) de mots ({n_prompts} mots), "
              f"{len(noise)} session(s) de bruit ({hours * 60:.1f} min)")
        print(f"{'seuil':>7} | {'détectés':>9} | {'mauvais mot':>11} | {'ratés':>6} | {'fausses alarmes / h':>19}")
        print("-" * 66)
        rows = []
        for thr in THRESHOLDS:
            g = wr = m = 0
            for s in words:
                a, b, c, _ = score_words(s, thr)
                g, wr, m = g + a, wr + b, m + c
            fa = sum(false_alarms(s, thr)[0] for s in noise)
            det = 100.0 * g / n_prompts if n_prompts else float("nan")
            fah = fa / hours if hours else float("nan")
            rows.append((thr, det, fah))
            print(f"{thr:>5} % | {det:>7.0f} % | {100.0 * wr / max(n_prompts, 1):>9.0f} % | "
                  f"{100.0 * m / max(n_prompts, 1):>4.0f} % | {fah:>19.0f}")
        curves[name] = rows

        if words:   # détail par mot, au seuil de la carte de la dernière session
            thr = words[-1].get("seuil_carte") or 85
            tot = {w: [0, 0] for w in KEYWORDS}
            for s in words:
                for w, (a, b) in score_words(s, thr)[3].items():
                    tot[w][0] += a
                    tot[w][1] += b
            print(f"\npar mot, au seuil {thr} % : " +
                  ", ".join(f"{w} {a}/{b}" for w, (a, b) in tot.items() if b))

    plot(curves, args.noms)


def plot(curves, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib absent : pas de courbe)")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = ["#2a6fdb", "#e0700b", "#2a9d5c"]
    for (name, rows), col in zip(curves.items(), colors):
        rows = [r for r in rows if r[1] == r[1] and r[2] == r[2]]       # sans NaN
        if not rows:
            continue
        x, y = [r[2] for r in rows], [r[1] for r in rows]
        ax.plot(x, y, "-o", color=col, label=name, markersize=4)
        for thr, det, fah in rows[1::2]:
            ax.annotate(f"{thr}", (fah, det), textcoords="offset points", xytext=(4, 4),
                        fontsize=7, color=col)
    ax.set_xscale("log")                     # de quelques dizaines à quelques milliers par heure
    ax.set_xlabel("fausses alarmes par heure (conversation / télé, échelle log)")
    ax.set_ylabel("mots-clés détectés (%)")
    ax.set_title("Détection en temps réel sur la carte, selon le seuil (%)")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "_".join(names) + ".png")
    fig.savefig(path, dpi=150)
    print(f"\nCourbe : {os.path.relpath(path)}")


# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("mots", "bruit"):
        p = sub.add_parser(mode)
        p.add_argument("--nom", required=True, help="nom de la mesure (ex. avant, apres)")
        p.add_argument("--port", default="/dev/ttyACM0")
        p.add_argument("--baud", type=int, default=115200)
        if mode == "mots":
            p.add_argument("--repeter", type=int, default=5, help="répétitions de chaque mot")
            p.add_argument("--mots", nargs="*", choices=KEYWORDS, help="sous-ensemble de mots")
        else:
            p.add_argument("--minutes", type=float, default=10)
            p.add_argument("--description", default="", help="ex. 'conversation à 2', 'télé'")
    p = sub.add_parser("rapport")
    p.add_argument("noms", nargs="+", help="une ou plusieurs mesures à comparer")
    args = ap.parse_args()
    {"mots": run_words, "bruit": run_noise, "rapport": run_report}[args.mode](args)


if __name__ == "__main__":
    main()
