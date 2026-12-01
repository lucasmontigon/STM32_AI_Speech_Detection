"""
PHASE 3 — Mesure sur la carte de la chaîne complète audio -> MFCC -> réseau, sans manipulation à la main.

  1. exporte le modèle du run en C (nucleo-kws/generated/model_data.cc, comme bench_board.py)
  2. génère les tables MFCC et les clips audio pour CE modèle (gen_mfcc_data.py)
  3. compile le programme audio (make APP=audio), relève sa taille
  4. flashe la carte, lit le port série jusqu'à "=== FIN ===", enregistre tout dans results/

Utilisation (carte branchée) :
    python bench_audio.py --run ../phase1/phase1/runs_v/tcnn_v_32_48_d2_k5_s2_s0
Prérequis : nucleo-kws/setup_cmsis_dsp.sh lancé une fois, python -m pip install pyserial
"""
import argparse, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "..", "phase1", "phase1")
sys.path.insert(0, P1)
from export_to_c import export                                       # noqa: E402

F_CPU_MHZ = 180


def sh(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], sep="\n")
        sys.exit(f"échec de : {' '.join(cmd)}")
    return r.stdout


def firmware_size(fw):
    for line in sh(["make", "APP=audio", "size"], fw).splitlines():
        p = line.split()
        if len(p) >= 6 and all(x.isdigit() for x in p[:4]):
            text, data, bss = map(int, p[:3])
            return {"flash_bytes": text + data, "ram_static_bytes": data + bss}
    sys.exit("taille du firmware introuvable dans 'make APP=audio size'")


def flash_and_read(fw, port, timeout_s):
    import serial
    with serial.Serial(port, 115200, timeout=0.5) as ser:
        ser.reset_input_buffer()
        sh(["make", "APP=audio", "flash"], fw)
        t0, buf = time.time(), b""
        while time.time() - t0 < timeout_s:
            buf += ser.read(4096)
            text = buf.decode(errors="replace")
            if "=== FIN ===" in text or "ERREUR" in text:
                time.sleep(0.3)
                buf += ser.read(4096)
                break
    return buf.decode(errors="replace").replace("\r", "").splitlines()


def parse(lines):
    txt = "\n".join(lines)

    def get(pat, cast=int):
        m = re.search(pat, txt)
        return cast(m.group(1)) if m else None

    res = {
        "tables_for": get(r"tables\s*:\s*MFCC et clips generes pour (\S+)", str),
        "arena_used_bytes": get(r"arene\s*:\s*(\d+) /"),
        "input_exact_clips": get(r"entree int8 identique au PC\s*:\s*(\d+)"),
        "n_clips": get(r"entree int8 identique au PC\s*:\s*\d+ / (\d+)"),
        "input_values_different": get(r"\((\d+) valeurs differentes au total"),
        "input_max_diff": get(r"ecart max (\d+)\)"),
        "output_exact": get(r"sortie identique au PC \(octet pres\)\s*:\s*(\d+)"),
        "same_class_as_pc": get(r"meme classe que le PC\s*:\s*(\d+)"),
        "correct": get(r"bonnes reponses\s*:\s*(\d+)"),
        "mfcc_frame_cycles": get(r"MFCC d'une trame \(moyenne\)\s*:\s*(\d+) cycles"),
        "mfcc_frame_cycles_max": get(r"MFCC d'une trame \(pire cas\)\s*:\s*(\d+) cycles"),
        "mfcc_clip_cycles": get(r"MFCC d'1 s \(49 trames\)\s*:\s*(\d+) cycles"),
        "net_cycles": get(r"reseau\s*:\s*(\d+) cycles"),
        "total_cycles": get(r"total audio -> decision\s*:\s*(\d+) cycles"),
        "error": get(r"ERREUR : (.*)", str),
    }
    stages = {m.group(1).strip(): int(m.group(2))
              for m in re.finditer(r"^(window|power|mel filters|fenetre|energie|filtres mel|FFT|log|DCT)\s*:\s*(\d+) cycles", txt, re.M)}
    res["mfcc_stage_cycles_per_frame"] = stages
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run déployé, ex. ../phase1/phase1/runs_v/tcnn_v_32_48_d2_k5_s2_s0")
    ap.add_argument("--fw", default=os.path.join(HERE, "..", "nucleo-kws"))
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--n-board", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=90)
    args = ap.parse_args()
    run, fw = os.path.normpath(args.run), os.path.normpath(args.fw)
    name = os.path.basename(run)
    out = os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)

    print(f"1) export C du modèle {name}...")
    export(os.path.join(run, "model_int8.tflite"), os.path.join(run, "board_test_vectors.npz"),
           os.path.join(run, "quant_params.json"), os.path.join(fw, "generated"), run_name=name)
    print("2) tables MFCC et clips audio...")
    sh([sys.executable, os.path.join(HERE, "gen_mfcc_data.py"), "--run", run, "--fw", fw,
        "--n-board", str(args.n_board)], HERE)
    print("3) compilation (make APP=audio)...")
    sh(["make", "APP=audio"], fw)
    size = firmware_size(fw)
    print(f"   firmware : flash {size['flash_bytes'] / 1024:.1f} Ko / 512, RAM statique {size['ram_static_bytes'] / 1024:.1f} Ko / 128")
    print("4) flash + lecture du port série...")
    lines = flash_and_read(fw, args.port, args.timeout)
    open(os.path.join(out, "board_audio_log.txt"), "w").write("\n".join(lines) + "\n")
    res = parse(lines)
    if res["error"]:
        sys.exit(f"la carte signale une erreur : {res['error']} (voir results/board_audio_log.txt)")
    if res["total_cycles"] is None:
        sys.exit("sortie incomplète : voir results/board_audio_log.txt (port, RESET, timeout ?)")
    if res["tables_for"] != name:
        sys.exit(f"la carte exécute des tables pour '{res['tables_for']}' au lieu de '{name}' : flash non effectué ?")

    ms = lambda c: round(c / (F_CPU_MHZ * 1000.0), 3)
    res.update(size)
    res.update({"run": name, "mfcc_frame_ms": ms(res["mfcc_frame_cycles"]), "mfcc_clip_ms": ms(res["mfcc_clip_cycles"]),
                "net_ms": ms(res["net_cycles"]), "total_ms": ms(res["total_cycles"]),
                "measured_at": time.strftime("%Y-%m-%d %H:%M")})
    json.dump(res, open(os.path.join(out, "board_audio.json"), "w"), indent=2, ensure_ascii=False)

    n = res["n_clips"]
    print(f"\n{name}, {n} clips audio")
    print(f"   entrée int8 identique au PC : {res['input_exact_clips']}/{n} clips "
          f"({res['input_values_different']} valeurs différentes, écart max {res['input_max_diff']})")
    print(f"   sortie identique au PC      : {res['output_exact']}/{n}, même classe : {res['same_class_as_pc']}/{n}, "
          f"bonnes réponses : {res['correct']}/{n}")
    print(f"   MFCC : {res['mfcc_frame_ms'] * 1000:.0f} µs par trame, {res['mfcc_clip_ms']:.2f} ms pour 1 s")
    print(f"   réseau : {res['net_ms']:.2f} ms   total audio -> décision : {res['total_ms']:.2f} ms")
    for s, c in res["mfcc_stage_cycles_per_frame"].items():
        print(f"     {s:<12s} {c:>7d} cycles / trame")
    print(f"   -> {out}/board_audio.json, board_audio_log.txt")


if __name__ == "__main__":
    main()
