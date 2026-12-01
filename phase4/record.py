"""
PHASE 4, étape 1 — Enregistrer avec le micro MAX9814 de la carte, et vérifier que le son est exploitable.

La carte (make APP=record flash) enregistre 1 s à 16 kHz sur commande et l'envoie en binaire.
Ce script :
  - déclenche l'enregistrement (ou attend un appui sur le bouton bleu),
  - sauvegarde le son en WAV (int16, centré, comme les fichiers de Speech Commands),
  - mesure le niveau, le bruit de fond et la saturation, et les compare aux clips du dataset,
  - passe le clip dans le modèle (sur PC, mêmes MFCC que la carte) et affiche le mot reconnu.

Utilisation :
    python record.py test                       un enregistrement, avec le diagnostic
    python record.py test --bouton              attend un appui sur le bouton bleu au lieu de lancer tout de suite
    python record.py session yes no up down     un enregistrement par mot annoncé (Entrée pour lancer chacun)
    python record.py session --tous --repeter 3 les 10 mots-clés, 3 fois chacun
Options : --port /dev/ttyACM0  --run <dossier du modèle>  --out enregistrements/
Prérequis : python -m pip install pyserial
"""
import argparse, json, os, sys, time, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "..", "phase1", "phase1")
sys.path.insert(0, P1)

BAUD = 460800
RATE = 16000
N = 16000
ADC_FULL = 4096
KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
DEFAULT_RUN = os.path.join(P1, "runs_v", "tcnn_v_32_48_d2_k5_s2_s0")


# ------------------------------------------------------------------ liaison avec la carte
def open_port(port):
    import serial
    ser = serial.Serial(port, BAUD, timeout=0.2)
    time.sleep(0.1)
    ser.reset_input_buffer()
    ser.write(b"p")
    t0 = time.time()
    buf = b""
    while time.time() - t0 < 2:
        buf += ser.read(256)
        if b"PRET" in buf:
            return ser
    sys.exit(f"pas de réponse de la carte sur {port} à {BAUD} bauds.\n"
             "-> as-tu flashé l'enregistreur (cd nucleo-kws && make APP=record flash) ?")


def read_line(ser, timeout):
    t0, line = time.time(), b""
    while time.time() - t0 < timeout:
        c = ser.read(1)
        if not c:
            continue
        if c == b"\n":
            return line.decode(errors="replace").strip()
        line += c
    return None


def record(ser, wait_button=False):
    """Retourne les 16 000 valeurs ADC brutes (0..4095) d'un enregistrement d'1 s."""
    ser.reset_input_buffer()
    if not wait_button:
        ser.write(b"r")
    timeout = 600 if wait_button else 5
    t0 = time.time()
    while time.time() - t0 < timeout:
        line = read_line(ser, timeout)
        if line is None:
            break
        if line.startswith("ERREUR"):
            sys.exit(f"la carte signale : {line}")
        if line.startswith("AUDIO"):
            n = int(line.split()[1])
            raw = b""
            while len(raw) < 2 * n:
                chunk = ser.read(2 * n - len(raw))
                if not chunk:
                    sys.exit("réception interrompue (câble, débit ?)")
                raw += chunk
            fin = read_line(ser, 2)
            x = np.frombuffer(raw, dtype="<u2").astype(np.int64)
            if fin is None or not fin.startswith("FIN") or int(fin.split()[1]) != int(x.sum() % 2**32):
                sys.exit(f"somme de contrôle incorrecte ({fin!r}) : transmission corrompue")
            return x
    sys.exit("pas d'enregistrement reçu")


# ------------------------------------------------------------------ conversion et diagnostic
def to_int16(raw):
    """ADC 12 bits centré sur ~1,25 V -> int16 centré, pleine échelle ADC = pleine échelle int16.
    On retire la composante continue (moyenne du clip)."""
    x = (raw - raw.mean()) * (65536 / ADC_FULL)
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def dbfs(x):
    r = np.sqrt(np.mean((x.astype(np.float64) / 32768) ** 2))
    return 20 * np.log10(max(r, 1e-9))


def frame_levels(x, n=320):
    f = x[: len(x) // n * n].astype(np.float64).reshape(-1, n) / 32768
    return 20 * np.log10(np.maximum(np.sqrt((f ** 2).mean(1)), 1e-9))


def diagnose(raw, x, ref):
    lv = frame_levels(x)
    noise, speech = np.percentile(lv, 10), np.percentile(lv, 95)
    clip = int(((raw <= 2) | (raw >= ADC_FULL - 3)).sum())
    dc_v = raw.mean() * 3.3 / ADC_FULL
    print(f"   composante continue : {raw.mean():.0f} / 4095 ({dc_v:.2f} V ; attendu ~1,25 V)")
    print(f"   crête               : {np.abs(x).max() / 32768 * 100:.0f} % de la pleine échelle"
          + (f"   SATURATION : {clip} échantillons" if clip else ""))
    print(f"   bruit de fond       : {noise:.0f} dBFS   (dataset : {ref['noise']:.0f} dBFS)")
    print(f"   parole (crête 20 ms): {speech:.0f} dBFS   (dataset : {ref['speech']:.0f} dBFS)")
    print(f"   rapport parole/bruit: {speech - noise:.0f} dB   (dataset : {ref['speech'] - ref['noise']:.0f} dB)")
    warn = []
    if not 0.9 < dc_v < 1.6:
        warn.append("composante continue anormale : vérifie OUT -> A0 et l'alimentation 3V3")
    if clip:
        warn.append("saturation : passe GAIN à VDD (40 dB) ou parle plus loin")
    if speech - noise < 15:
        warn.append("parole à peine au-dessus du bruit : parle plus près, ou vérifie le branchement")
    for w in warn:
        print(f"   ATTENTION : {w}")


def dataset_reference():
    """Niveaux de référence, mesurés sur les 50 clips audio du test gardés dans features_v1.npz."""
    d = np.load(os.path.join(P1, "features_v1.npz"))
    lv = np.concatenate([frame_levels(a) for a in d["test_audio"]])
    per_clip = [frame_levels(a) for a in d["test_audio"]]
    return {"noise": float(np.median([np.percentile(l, 10) for l in per_clip])),
            "speech": float(np.median([np.percentile(l, 95) for l in per_clip])),
            "all": float(np.median(lv))}


class Model:
    """Le modèle déployé, exécuté sur PC avec exactement la chaîne de la carte (features.py + int8)."""
    def __init__(self, run):
        import tensorflow as tf
        import features
        self.mfcc = features.mfcc
        d = np.load(os.path.join(P1, "features_v1.npz"))
        self.mean, self.std = d["mean"], d["std"]
        self.classes = json.loads(str(d["meta"]))["classes"]
        qp = json.load(open(os.path.join(run, "quant_params.json")))
        self.scale, self.zp = qp["input"]["scale"], qp["input"]["zero_point"]
        self.oscale, self.ozp = qp["output"]["scale"], qp["output"]["zero_point"]
        self.it = tf.lite.Interpreter(model_path=os.path.join(run, "model_int8.tflite"),
                                      experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        self.it.allocate_tensors()
        self.i, self.o = self.it.get_input_details()[0], self.it.get_output_details()[0]

    def predict(self, x_int16):
        m = self.mfcc(x_int16)
        v = ((m - self.mean) / self.std).astype(np.float32)
        q = np.clip(np.round(v / self.scale + self.zp), -128, 127).astype(np.int8)
        self.it.set_tensor(self.i["index"], q.reshape(self.i["shape"]))
        self.it.invoke()
        p = (self.it.get_tensor(self.o["index"]).ravel().astype(np.float32) - self.ozp) * self.oscale
        return p


def save_wav(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(x.astype("<i2").tobytes())


def show_prediction(model, x, expected=None):
    p = model.predict(x)
    top = np.argsort(p)[::-1][:3]
    best = model.classes[top[0]]
    mark = "" if expected is None else ("   OK" if best == expected else f"   (attendu : {expected})")
    print(f"   modèle : {best} ({p[top[0]] * 100:.0f} %)   puis "
          + ", ".join(f"{model.classes[k]} {p[k] * 100:.0f} %" for k in top[1:]) + mark)
    return best


# ------------------------------------------------------------------ programme principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "session"])
    ap.add_argument("mots", nargs="*", help="mots à enregistrer (mode session)")
    ap.add_argument("--tous", action="store_true", help="les 10 mots-clés")
    ap.add_argument("--repeter", type=int, default=1)
    ap.add_argument("--bouton", action="store_true", help="déclencher avec le bouton bleu de la carte")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--out", default=os.path.join(HERE, "enregistrements"))
    ap.add_argument("--sans-modele", action="store_true", help="ne pas charger TensorFlow")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ref = dataset_reference()
    model = None if args.sans_modele else Model(args.run)
    ser = open_port(args.port)
    print(f"carte prête sur {args.port}")

    if args.mode == "test":
        todo = [None]
    else:
        words = KEYWORDS if args.tous else args.mots
        if not words:
            sys.exit("indique des mots (ex. : session yes no) ou --tous")
        todo = [w for _ in range(args.repeter) for w in words]

    results = []
    for k, word in enumerate(todo, 1):
        label = word or "test"
        if args.bouton:
            print(f"\n[{k}/{len(todo)}] appuie sur le bouton bleu, puis dis « {label} »...")
        else:
            input(f"\n[{k}/{len(todo)}] Entrée, puis dis « {label} » pendant la seconde qui suit (LED allumée)... ")
        raw = record(ser, wait_button=args.bouton)
        x = to_int16(raw)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(args.out, f"{label}_{stamp}_{k:02d}")
        save_wav(base + ".wav", x)
        np.save(base + "_adc.npy", raw.astype(np.uint16))
        print(f" -> {os.path.relpath(base, HERE)}.wav")
        diagnose(raw, x, ref)
        if model is not None:
            results.append((word, show_prediction(model, x, word)))

    if args.mode == "session" and model is not None:
        ok = sum(w == p for w, p in results)
        print(f"\n=== {ok} / {len(results)} mots reconnus par le modèle (sur PC, son du micro de la carte) ===")


if __name__ == "__main__":
    main()
