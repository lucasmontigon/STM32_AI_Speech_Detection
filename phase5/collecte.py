#!/usr/bin/env python3
"""
Phase 5, étape 2 — Enregistre en continu le son du micro de la carte, pour le fine-tuning.

Firmware : l'enregistreur de la phase 4 (make -C nucleo-kws APP=record flash), commande 'c'.

    python collecte.py parole --nom podcast_nutrition --minutes 5 --note "France Inter, émission X"
    python collecte.py bruit  --nom piece_soir --minutes 3 --note "fenêtre ouverte, frigo"

Catégories :
    parole   conversation, podcast, télé, radio : tout ce qui parle SANS être un mot-clé
             (servira d'exemples « unknown »)
    bruit    son ambiant sans parole : pièce calme, ventilateur, rue, musique sans paroles
             (servira d'exemples « silence »)

IMPORTANT : ne jamais enregistrer ici le contenu qui sert à la mesure (mesure.py bruit),
sinon la mesure « après » ne voudrait plus rien dire.

Fichiers : phase5/collecte/<catégorie>/<nom>_<date>.wav (int16, 16 kHz), plus les valeurs ADC
brutes (_adc.npy) et une fiche (_info.json : note, durée, paquets perdus).
Le WAV est converti exactement comme dans le firmware temps réel (main_stream.cc) : moyenne
glissante retirée (constante de temps 0,3 s), puis x16 (pleine échelle ADC = pleine échelle int16).
"""
import argparse
import json
import os
import sys
import threading
import time
import wave

import numpy as np

try:                       # chargé ici, AVANT l'enregistrement : l'importer pendant le flux bloquait
    from scipy.signal import lfilter        # la lecture ~1 s et faisait perdre des paquets
except ImportError:
    lfilter = None

BAUD = 460800
HOP = 320
SAMPLE_RATE = 16000
DC_TAU = 4800.0
SYNC = b"\xa5\x5a"
D_LEN = 3 + 2 + 2 * HOP + 2          # A5 5A 'D' + numéro + 320 échantillons + somme
E_LEN = 3 + 4 + 4                    # A5 5A 'E' + paquets + retards

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "collecte")


def to_int16(raw):
    """Valeurs ADC -> int16, comme main_stream.cc (moyenne glissante IIR, puis x16)."""
    x = raw.astype(np.float64)
    a = 1.0 / DC_TAU
    if lfilter is not None:
        dc, _ = lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])
    else:                                                 # plus lent, même résultat
        dc = np.empty_like(x)
        d = x[0]
        for i, v in enumerate(x):
            d += (v - d) * a
            dc[i] = d
    s = (x - dc) * 16.0
    return np.clip(np.round(s), -32768, 32767).astype(np.int16)


def dbfs(x):
    r = np.sqrt(np.mean((x.astype(np.float64) / 32768.0) ** 2)) if len(x) else 0.0
    return 20 * np.log10(max(r, 1e-9))


class Parser:
    """Découpe le flux binaire en paquets ; vérifie la somme et la continuité des numéros."""

    def __init__(self):
        self.buf = bytearray()
        self.chunks = []
        self.expected = None
        self.lost = self.bad = 0
        self.end = None                                   # (paquets, retards) annoncés par la carte

    def feed(self, data):
        self.buf += data
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                del self.buf[:-1]
                return
            if i:
                del self.buf[:i]
            if len(self.buf) < 3:
                return
            kind = self.buf[2]
            if kind == ord("D"):
                if len(self.buf) < D_LEN:
                    return
                seq = int.from_bytes(self.buf[3:5], "little")
                samples = np.frombuffer(bytes(self.buf[5:5 + 2 * HOP]), dtype="<u2")
                ck = int.from_bytes(self.buf[5 + 2 * HOP:D_LEN], "little")
                if int(samples.sum()) & 0xFFFF != ck:
                    self.bad += 1
                    del self.buf[:2]                       # resynchronisation
                    continue
                if self.expected is not None and seq != self.expected:
                    gap = (seq - self.expected) & 0xFFFF
                    self.lost += gap
                    fill = self.chunks[-1][-1] if self.chunks else 2048
                    self.chunks.append(np.full(gap * HOP, fill, dtype=np.uint16))   # garde la durée
                self.chunks.append(samples.copy())
                self.expected = (seq + 1) & 0xFFFF
                del self.buf[:D_LEN]
            elif kind == ord("E"):
                if len(self.buf) < E_LEN:
                    return
                self.end = (int.from_bytes(self.buf[3:7], "little"), int.from_bytes(self.buf[7:11], "little"))
                del self.buf[:E_LEN]
                return
            else:
                del self.buf[:2]

    def samples(self):
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.uint16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("categorie", choices=["parole", "bruit"])
    ap.add_argument("--nom", required=True, help="nom court du contenu (ex. podcast_nutrition)")
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--note", default="", help="description libre (source, volume, distance...)")
    ap.add_argument("--port", default="/dev/ttyACM0")
    args = ap.parse_args()

    import serial
    try:
        ser = serial.Serial(args.port, BAUD, timeout=0.1)
    except serial.SerialException as e:
        sys.exit(f"Impossible d'ouvrir {args.port} : {e}")

    time.sleep(0.2)
    ser.reset_input_buffer()
    ser.write(b"p")
    t = time.time()
    resp = b""
    while b"PRET" not in resp and time.time() - t < 2:
        resp += ser.read(64)
    if b"PRET" not in resp:
        sys.exit("La carte ne répond pas : est-ce bien l'enregistreur (make -C nucleo-kws APP=record flash) ?")

    print(f"Enregistrement « {args.categorie} » : {args.nom}, {args.minutes:g} min. Ctrl+C pour arrêter plus tôt.")
    input("Lance le son, puis Entrée pour commencer...")
    ser.reset_input_buffer()
    ser.write(b"c")
    t = time.time()
    head = b""
    while b"FLUX" not in head and time.time() - t < 2:
        head += ser.read(16)
    if b"FLUX" not in head:
        sys.exit("La carte n'a pas démarré le mode continu ('c').")
    parser = Parser()
    parser.feed(head[head.index(b"FLUX") + 5:])

    # Lecture du port dans un fil à part : le tampon série de Linux ne garde que ~125 ms de son,
    # l'affichage ne doit jamais pouvoir retarder la lecture.
    running = [True]

    def reader():
        while running[0]:
            data = ser.read(4096)
            if data:
                parser.feed(data)
            if parser.end is not None:
                return
    th = threading.Thread(target=reader, daemon=True)
    th.start()

    total = args.minutes * 60
    t0 = time.time()
    try:
        while time.time() - t0 < total:
            time.sleep(min(5.0, max(0.0, total - (time.time() - t0))))
            chunks = parser.chunks[-250:]                       # les ~5 dernières secondes
            x = to_int16(np.concatenate(chunks)) if chunks else np.zeros(0, np.int16)
            done = len(parser.chunks) * HOP / SAMPLE_RATE
            print(f"  {done / 60:5.1f} min  niveau {dbfs(x):6.1f} dBFS   perdus {parser.lost}  erreurs {parser.bad}",
                  flush=True)
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    ser.write(b"s")
    th.join(timeout=3)
    running[0] = False
    th.join(timeout=1)
    ser.close()

    raw = parser.samples()
    if not len(raw):
        sys.exit("Aucun son reçu.")
    x = to_int16(raw)
    folder = os.path.join(OUT_DIR, args.categorie)
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, f"{args.nom}_{time.strftime('%Y%m%d_%H%M%S')}")
    with wave.open(base + ".wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(x.astype("<i2").tobytes())
    np.save(base + "_adc.npy", raw)
    sent, late = parser.end if parser.end else (None, None)
    info = {"categorie": args.categorie, "nom": args.nom, "note": args.note, "date": time.strftime("%Y-%m-%d %H:%M"),
            "duree_s": len(raw) / SAMPLE_RATE, "paquets_envoyes": sent, "paquets_perdus": parser.lost,
            "paquets_corrompus": parser.bad, "retards_carte": late, "niveau_dbfs": round(dbfs(x), 1)}
    with open(base + "_info.json", "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)

    print(f"\n{len(raw) / SAMPLE_RATE / 60:.1f} min enregistrées, niveau moyen {dbfs(x):.1f} dBFS")
    print(f"paquets : {sent} envoyés par la carte, {parser.lost} perdus, {parser.bad} corrompus, retards carte {late}")
    if parser.lost or parser.bad or late:
        print("Attention : son incomplet (voir ci-dessus). Les trous sont remplis pour garder la durée.")
    print(f"-> {os.path.relpath(base)}.wav")


if __name__ == "__main__":
    main()
