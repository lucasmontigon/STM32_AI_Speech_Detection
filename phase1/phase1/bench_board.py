"""
PHASE 1 — Mesure d'un run sur la carte, sans manipulation à la main.

  1. exporte le modèle et les vecteurs de test en C (nucleo-kws/generated/)
  2. compile le firmware et relève sa taille (flash / RAM)
  3. ouvre le port série, flashe la carte, lit la sortie jusqu'à "=== FIN ==="
  4. vérifie la validation à l'octet près et le budget, enregistre tout dans le run

Utilisation :
    python bench_board.py --run runs/dscnn_xs_s0
    python bench_board.py --run runs/dscnn_xs_s0 --fw ../../nucleo-kws --port /dev/ttyACM0
Prérequis : python -m pip install pyserial
"""
import argparse, csv, json, os, re, subprocess, sys, time

from export_to_c import export

# ---- budget FIGÉ de la phase 1
BUDGET_MS = 20.0
BUDGET_ARENA = 40 * 1024
BUDGET_MODEL = 256 * 1024
F_CPU_MHZ = 180


def sh(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], sep="\n")
        sys.exit(f"échec de : {' '.join(cmd)}")
    return r.stdout


def firmware_size(fw):
    out = sh(["make", "size"], fw)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 6 and all(p.isdigit() for p in parts[:4]):
            text, data, bss = map(int, parts[:3])
            return {"flash_bytes": text + data, "ram_static_bytes": data + bss}
    sys.exit("taille du firmware introuvable dans la sortie de 'make size'")


def flash_and_read(fw, port, timeout_s):
    import serial                                       # pyserial
    lines = []
    with serial.Serial(port, 115200, timeout=0.5) as ser:
        ser.reset_input_buffer()
        sh(["make", "flash"], fw)                       # st-flash --reset : le test démarre aussitôt
        t0, buf = time.time(), b""
        while time.time() - t0 < timeout_s:
            buf += ser.read(4096)
            text = buf.decode(errors="replace")
            if "=== FIN ===" in text or "ERREUR" in text:
                time.sleep(0.3)
                buf += ser.read(4096)
                break
        lines = buf.decode(errors="replace").replace("\r", "").splitlines()
    return lines


def parse(lines):
    txt = "\n".join(lines)
    get = lambda pat, cast=int: cast(re.search(pat, txt).group(1)) if re.search(pat, txt) else None
    res = {
        "run_name": get(r"run\s*:\s*(\S+)", str),
        "model_bytes": get(r"modele\s*:\s*(\d+) octets"),
        "arena_used_bytes": get(r"arene\s*:\s*(\d+) /"),
        "exact_outputs": get(r"identiques au PC \(octet pres\)\s*:\s*(\d+)"),
        "n_tests": get(r"identiques au PC \(octet pres\)\s*:\s*\d+ / (\d+)"),
        "correct": get(r"bonnes reponses\s*:\s*(\d+)"),
        "cycles_avg": get(r"cycles par inference : moy (\d+)"),
        "cycles_min": get(r"cycles par inference : moy \d+, min (\d+)"),
        "cycles_max": get(r"min \d+, max (\d+)"),
        "overhead_cycles": get(r"surcout interpreteur\s*\|\s*\|\s*(\d+)"),
        "error": get(r"ERREUR : (.*)", str),
    }
    layers = []
    for m in re.finditer(r"^\s*(\d+) \| (\S+)\s*\| (.+?)\s*\| +(\d+) \| +(\d+) \|", txt, re.M):
        layers.append({"index": int(m.group(1)), "op": m.group(2), "desc": m.group(3).strip(),
                       "macs": int(m.group(4)), "cycles": int(m.group(5))})
    return res, layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--fw", default="../../nucleo-kws")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--timeout", type=float, default=90)
    args = ap.parse_args()
    if not os.path.isfile(os.path.join(args.fw, "Makefile")):
        sys.exit(f"Makefile du firmware introuvable dans {os.path.abspath(args.fw)}\n"
                 f"-> indique le dossier nucleo-kws avec --fw, par exemple : --fw ../../nucleo-kws")
    run = os.path.normpath(args.run)
    name = os.path.basename(run)
    R = lambda f: os.path.join(run, f)

    print(f"1) export C de {name}...")
    export(R("model_int8.tflite"), R("board_test_vectors.npz"), R("quant_params.json"),
           os.path.join(args.fw, "generated"), run_name=name)
    print("2) compilation...")
    sh(["make"], args.fw)
    size = firmware_size(args.fw)
    print(f"   firmware : flash {size['flash_bytes']} o, RAM statique {size['ram_static_bytes']} o")
    print("3) flash + lecture du port série...")
    lines = flash_and_read(args.fw, args.port, args.timeout)
    open(R("board_log.txt"), "w").write("\n".join(lines) + "\n")
    res, layers = parse(lines)

    if res["error"]:
        sys.exit(f"la carte signale une erreur : {res['error']} (voir {R('board_log.txt')})")
    if res["cycles_avg"] is None:
        sys.exit(f"sortie incomplète : voir {R('board_log.txt')} (port, RESET, timeout ?)")
    if res["run_name"] != name:
        sys.exit(f"la carte exécute '{res['run_name']}' au lieu de '{name}' : flash non effectué ?")

    ms = res["cycles_avg"] / (F_CPU_MHZ * 1000.0)
    board = {**res, **size, "latency_ms": round(ms, 3),
             "valid": res["exact_outputs"] == res["n_tests"],
             "within_budget": (ms <= BUDGET_MS and res["arena_used_bytes"] <= BUDGET_ARENA
                               and res["model_bytes"] <= BUDGET_MODEL),
             "budget": {"ms": BUDGET_MS, "arena": BUDGET_ARENA, "model": BUDGET_MODEL},
             "measured_at": time.strftime("%Y-%m-%d %H:%M")}
    tflm_version = os.path.join(args.fw, "tflm", "VERSION")
    if os.path.exists(tflm_version):
        board["tflm_version"] = open(tflm_version).read().strip()

    metrics = json.load(open(R("metrics.json")))
    metrics["board"] = board
    json.dump(metrics, open(R("metrics.json"), "w"), indent=2)
    with open(R("board_layers.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "op", "desc", "macs", "cycles"])
        w.writeheader()
        w.writerows(layers)

    print(f"\n{name}")
    print(f"   validation à l'octet près : {res['exact_outputs']}/{res['n_tests']}"
          + ("" if board["valid"] else "   <-- ÉCHEC : mesure à ne pas retenir"))
    print(f"   latence  : {ms:.2f} ms  ({res['cycles_avg']} cycles)   budget {BUDGET_MS:.0f} ms")
    print(f"   arène    : {res['arena_used_bytes'] / 1024:.1f} Ko   budget {BUDGET_ARENA // 1024} Ko")
    print(f"   modèle   : {res['model_bytes'] / 1024:.1f} Ko   budget {BUDGET_MODEL // 1024} Ko")
    print(f"   firmware : flash {size['flash_bytes'] / 1024:.1f} Ko, RAM statique "
          f"{size['ram_static_bytes'] / 1024:.1f} Ko")
    print(f"   -> {'DANS' if board['within_budget'] else 'HORS'} budget")


if __name__ == "__main__":
    main()