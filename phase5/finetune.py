#!/usr/bin/env python3
"""
Phase 5, étape 3 — Fine-tuning du modèle déployé avec les sons enregistrés à travers la carte.

On repart des poids du modèle déployé (phase 2) et on continue l'entraînement, avec un pas
d'apprentissage 5 fois plus petit, sur :
    - tout le train de Speech Commands (features_v1.npz), pour ne pas oublier les mots-clés ;
    - les enregistrements de phase5/collecte/ découpés en clips d'1 s :
        parole/*.wav -> « unknown »   (conversation, podcasts : ce que le modèle doit rejeter)
        bruit/*.wav  -> « silence »   (bruit de fond du micro, sans parole)
    - les mots-clés dits à travers la carte : collecte/mots/<mot>_*.wav (record.py --out),
      pour que le modèle ne perde pas les vrais mots en apprenant à rejeter la parole
Même architecture, mêmes 12 sorties : seul le fichier du modèle change sur la carte.

Chaque enregistrement est coupé dans le temps : les premiers 80 % servent à l'entraînement, les
derniers 20 % à la validation (jamais vus pendant l'entraînement). Les trous de la liaison série
(valeurs ADC constantes) sont évités. Pour les mots-clés, les 20 % de répétitions les plus récentes
de chaque mot vont en validation ; chaque répétition d'entraînement donne WORD_COPIES variantes
(décalage de ±100 ms comblé avec le bruit de la pièce, volume varié).

    python finetune.py --nom ft1                 # entraîne -> phase5/runs/ft1/ et compare avant / après
    python finetune.py --nom ft1 --deployer      # quantification int8 et fichiers C pour la carte
                                                 # (entraîne d'abord si phase5/runs/ft1 n'existe pas)

Après --deployer :  make -C nucleo-kws APP=stream flash   puis   python mesure.py ... --nom apres
Pour revenir au modèle d'origine : python finetune.py --restaurer
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
P1 = os.path.join(ROOT, "phase1", "phase1")
P3 = os.path.join(ROOT, "phase3")
GENERATED = os.path.join(ROOT, "nucleo-kws", "generated")
BASE_RUN = os.path.join(P1, "runs_v", "tcnn_v_32_48_d2_k5_s2_s0")
sys.path.insert(0, P1)

CLIP = 16000
HOP_TRAIN = 4000          # clips d'entraînement tous les 0,25 s (décalages variés)
HOP_VAL = 8000            # clips de validation tous les 0,5 s
VAL_FRACTION = 0.2        # fin de chaque enregistrement réservée à la validation
GAIN = (0.6, 1.4)         # variation de volume des clips d'entraînement
GAP_MIN = 320             # au moins un paquet (20 ms) de valeurs ADC identiques = trou de la liaison

LR = 2e-4                 # phase 1 : 1e-3 ; plus petit pour ajuster sans tout réapprendre
BATCH = 64
MAX_EPOCHS = 15
PATIENCE = 4
THRESHOLD = 0.85          # seuil de la carte, pour compter les fausses acceptations
WORD_COPIES = 10          # variantes par mot-clé enregistré (il y en a peu face aux minutes de parole)
SHIFT_MAX = 1600          # ±100 ms, comme l'augmentation de Speech Commands (prepare_dataset.py)

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CATEGORIES = {"parole": "unknown", "bruit": "silence"}


def gap_mask(raw):
    """True sur les échantillons qui font partie d'une suite d'au moins GAP_MIN valeurs ADC identiques."""
    change = np.flatnonzero(np.diff(raw.astype(np.int32)) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(raw)]])
    mask = np.zeros(len(raw), bool)
    for a, b in zip(starts, ends):
        if b - a >= GAP_MIN:
            mask[a:b] = True
    return mask


def cut(x, bad, a, b, hop):
    """Débuts des clips d'1 s entièrement dans [a, b) et sans trou."""
    bad_cum = np.concatenate([[0], np.cumsum(bad)])
    return [s for s in range(a, b - CLIP + 1, hop) if bad_cum[s + CLIP] - bad_cum[s] == 0]


def load_collected(classes, rng):
    """Enregistrements de phase5/collecte -> (x_train int16, y_train, x_val, y_val, résumé)."""
    from scipy.io import wavfile
    xt, yt, xv, yv, summary = [], [], [], [], []
    for cat, label in CATEGORIES.items():
        for wav_path in sorted(glob.glob(os.path.join(HERE, "collecte", cat, "*.wav"))):
            sr, x = wavfile.read(wav_path)
            if sr != 16000 or x.dtype != np.int16:
                sys.exit(f"{wav_path} : attendu int16 à 16 kHz")
            raw_path = wav_path[:-4] + "_adc.npy"
            bad = gap_mask(np.load(raw_path)) if os.path.exists(raw_path) else np.zeros(len(x), bool)
            split = int(len(x) * (1 - VAL_FRACTION))
            tr = cut(x, bad, 0, split - CLIP, HOP_TRAIN)            # 1 s d'écart entre train et validation
            va = cut(x, bad, split, len(x), HOP_VAL)
            for s in tr:
                g = rng.uniform(*GAIN)
                xt.append(np.clip(np.round(x[s:s + CLIP] * g), -32768, 32767).astype(np.int16))
            xv += [x[s:s + CLIP] for s in va]
            yt += [classes.index(label)] * len(tr)
            yv += [classes.index(label)] * len(va)
            summary.append((cat, os.path.basename(wav_path), len(x) / 16000, len(tr), len(va), int(bad.sum())))
    if not xt:
        sys.exit(f"Aucun enregistrement dans {os.path.relpath(os.path.join(HERE, 'collecte'))}/ : lance d'abord collecte.py")
    return np.array(xt), np.array(yt), np.array(xv), np.array(yv), summary


def load_words(classes, noise, rng):
    """Mots-clés dits à travers la carte : collecte/mots/<mot>_*.wav -> (x_train, y_train, x_val, y_val, résumé)."""
    from scipy.io import wavfile
    by_word = {}
    for p in sorted(glob.glob(os.path.join(HERE, "collecte", "mots", "*.wav"))):
        word = os.path.basename(p).split("_")[0]
        if word in KEYWORDS:
            by_word.setdefault(word, []).append(p)          # tri par nom = ordre chronologique
    xt, yt, xv, yv, summary = [], [], [], [], []
    for word, paths in sorted(by_word.items()):
        n_val = max(1, round(len(paths) * VAL_FRACTION)) if len(paths) >= 3 else 0
        train, val = paths[:len(paths) - n_val], paths[len(paths) - n_val:]
        for p in train:
            x = wavfile.read(p)[1][:CLIP].astype(np.float32)
            for _ in range(WORD_COPIES):
                shift = int(rng.integers(-SHIFT_MAX, SHIFT_MAX + 1))
                y = np.roll(x, shift)
                if noise is not None and shift:                # le vide est comblé par le vrai bruit de la pièce
                    start = int(rng.integers(0, len(noise) - abs(shift)))
                    fill = noise[start:start + abs(shift)]
                    if shift > 0:
                        y[:shift] = fill
                    else:
                        y[shift:] = fill
                elif shift > 0:
                    y[:shift] = 0
                elif shift < 0:
                    y[shift:] = 0
                y = y * rng.uniform(*GAIN)
                xt.append(np.clip(np.round(y), -32768, 32767).astype(np.int16))
                yt.append(classes.index(word))
        for p in val:
            xv.append(wavfile.read(p)[1][:CLIP])
            yv.append(classes.index(word))
        summary.append((word, len(train), len(val)))
    if not xt:
        return None
    return np.array(xt), np.array(yt), np.array(xv), np.array(yv), summary


def room_noise():
    """Bruit de la pièce enregistré à travers la carte (collecte/bruit), pour combler les décalages."""
    from scipy.io import wavfile
    parts = [wavfile.read(p)[1].astype(np.float32) for p in sorted(glob.glob(os.path.join(HERE, "collecte", "bruit", "*.wav")))]
    return np.concatenate(parts) if parts else None


def load_phase4_words(classes):
    """Les mots-clés enregistrés à travers la carte en phase 4 (contrôle uniquement, jamais entraînés)."""
    from scipy.io import wavfile
    xs, ys = [], []
    for p in sorted(glob.glob(os.path.join(ROOT, "phase4", "enregistrements", "*.wav"))):
        word = os.path.basename(p).split("_")[0]
        if word in KEYWORDS:
            xs.append(wavfile.read(p)[1][:CLIP])
            ys.append(classes.index(word))
    return (np.array(xs), np.array(ys)) if xs else (None, None)


def to_features(audio, mean, std):
    from features import mfcc
    m = np.stack([mfcc(a) for a in audio])
    return ((m - mean) / std)[..., None].astype(np.float32)


def evaluate(model, sets, classes):
    """Mesures comparables avant / après, sur des données jamais entraînées."""
    kw_idx = [classes.index(w) for w in KEYWORDS]
    out = {}
    x, y = sets["test"]
    p = model.predict(x, verbose=0)
    out["test_acc"] = float((p.argmax(1) == y).mean())
    out["test_kw_acc"] = float((p.argmax(1) == y)[np.isin(y, kw_idx)].mean())
    x, y = sets["new_val"]
    p = model.predict(x, verbose=0)
    pred = p.argmax(1)
    neg = np.isin(y, [classes.index("unknown"), classes.index("silence")])
    false_kw = np.isin(pred, kw_idx) & (p.max(1) >= THRESHOLD) & neg
    out["new_val_acc"] = float((pred == y).mean())
    out["new_false_accept"] = float(false_kw.sum() / max(neg.sum(), 1))
    out["new_false_words"] = {classes[k]: int(((pred == k) & false_kw).sum()) for k in kw_idx
                              if ((pred == k) & false_kw).any()}
    for key, name in (("p4", "phase4_words"), ("words_val", "words_val")):
        if sets.get(key) is not None:
            x, y = sets[key]
            pred = model.predict(x, verbose=0).argmax(1)
            out[name] = f"{int((pred == y).sum())}/{len(y)}"
            out[name + "_errors"] = [f"{classes[a]}->{classes[b]}" for a, b in zip(y, pred) if a != b]
    return out


def show(title, m):
    print(f"\n{title}")
    print(f"   Speech Commands (test)              : {m['test_acc'] * 100:5.2f} %   (mots-clés seuls {m['test_kw_acc'] * 100:5.2f} %)")
    print(f"   tes enregistrements (validation)    : {m['new_val_acc'] * 100:5.2f} % bien classés")
    print(f"   fausses acceptations (>= {int(THRESHOLD * 100)} %)     : {m['new_false_accept'] * 100:5.2f} % des clips sans mot-clé "
          f"{m['new_false_words'] or ''}")
    if "phase4_words" in m:
        print(f"   tes mots-clés de la phase 4         : {m['phase4_words']}  {' '.join(m['phase4_words_errors'])}")
    if "words_val" in m:
        print(f"   tes mots-clés récents (validation)  : {m['words_val']}  {' '.join(m['words_val_errors'])}")


def run(cmd, cwd):
    print(f"\n$ {' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd)}   (dans {os.path.relpath(cwd, ROOT)}/)")
    subprocess.run([sys.executable] + cmd, cwd=cwd, check=True)


def deploy(run_dir):
    """Même chaîne qu'en phases 2 et 3 : int8, fichiers C du modèle, tables MFCC de la carte."""
    run(["quantize.py", "--run", run_dir], P1)
    run(["export_to_c.py", "--run", run_dir, "--out", GENERATED], P1)
    run(["gen_mfcc_data.py", "--run", run_dir], P3)
    print(f"\nModèle {os.path.basename(run_dir)} prêt. Sur la carte : make -C nucleo-kws APP=stream flash")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nom", help="nom du fine-tuning (dossier phase5/runs/<nom>)")
    ap.add_argument("--base", default=BASE_RUN, help="run de départ (modèle déployé)")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deployer", action="store_true", help="quantifie et écrit les fichiers C pour la carte")
    ap.add_argument("--restaurer", action="store_true", help="remet le modèle d'origine dans nucleo-kws/generated")
    args = ap.parse_args()

    if args.restaurer:
        run(["export_to_c.py", "--run", args.base, "--out", GENERATED], P1)
        run(["gen_mfcc_data.py", "--run", args.base], P3)
        print("\nModèle d'origine remis. Sur la carte : make -C nucleo-kws APP=stream flash")
        return
    if not args.nom:
        ap.error("--nom est obligatoire")

    run_dir = os.path.join(HERE, "runs", args.nom)
    if args.deployer and os.path.exists(os.path.join(run_dir, "model.keras")):
        print(f"{os.path.relpath(run_dir, ROOT)}/ existe déjà : déploiement seulement")
        deploy(run_dir)
        return

    import tensorflow as tf
    from train import load_features, per_class_recall

    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(run_dir, exist_ok=True)

    print("1) Données")
    data, meta, mean, std = load_features(os.path.join(P1, "features_v1.npz"))
    classes = meta["classes"]
    xt_a, yt, xv_a, yv, summary = load_collected(classes, rng)
    for cat, name, dur, ntr, nva, nbad in summary:
        print(f"   {cat:6s} {name:45s} {dur / 60:4.1f} min -> {ntr:4d} clips train, {nva:3d} val"
              + (f"  ({nbad / 16000:.1f} s de trous évités)" if nbad else ""))
    words = load_words(classes, room_noise(), rng)
    if words:
        wt_a, wyt, wv_a, wyv, wsum = words
        print("   mots   " + ", ".join(f"{w} {a}+{b}" for w, a, b in wsum)
              + f"  (répétitions train+validation ; x{WORD_COPIES} variantes en train)")
        xt_a, yt = np.concatenate([xt_a, wt_a]), np.concatenate([yt, wyt])
    else:
        print("   mots   aucun (collecte/mots/ vide)")
    x_new_tr, x_new_va = to_features(xt_a, mean, std), to_features(xv_a, mean, std)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = data["train"], data["val"], data["test"]
    p4x, p4y = load_phase4_words(classes)
    sets = {"test": (x_te, y_te), "new_val": (x_new_va, yv),
            "p4": (to_features(p4x, mean, std), p4y) if p4x is not None else None,
            "words_val": (to_features(wv_a, mean, std), wyv) if words and len(wyv) else None}
    print(f"   Speech Commands : train {len(y_tr)}, val {len(y_va)}, test {len(y_te)}")
    print(f"   tes enregistrements : train {len(yt)} clips, val {len(yv)} clips")

    model = tf.keras.models.load_model(os.path.join(args.base, "model.keras"))
    before = evaluate(model, sets, classes)
    show(f"2) AVANT (modèle {os.path.basename(args.base)})", before)

    print(f"\n3) Fine-tuning : pas {LR}, au plus {args.epochs} époques")
    x_all = np.concatenate([x_tr, x_new_tr])
    y_all = np.concatenate([y_tr, yt])
    x_val = np.concatenate([x_va, x_new_va] + ([sets["words_val"][0]] if sets["words_val"] else []))
    y_val = np.concatenate([y_va, yv] + ([wyv] if sets["words_val"] else []))
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    hist = model.fit(x_all, y_all, validation_data=(x_val, y_val), epochs=args.epochs,
                     batch_size=BATCH, verbose=2, shuffle=True,
                     callbacks=[tf.keras.callbacks.EarlyStopping(
                         monitor="val_accuracy", patience=PATIENCE, restore_best_weights=True)])
    after = evaluate(model, sets, classes)
    show("4) APRÈS", after)

    model.save(os.path.join(run_dir, "model.keras"))
    p_te = model.predict(x_te, verbose=0).argmax(1)
    base_metrics = json.load(open(os.path.join(args.base, "metrics.json")))
    metrics = {
        "arch": base_metrics["arch"], "seed": args.seed, "features": "features_v1.npz + phase5/collecte",
        "params": int(model.count_params()), "base_run": os.path.relpath(args.base, ROOT),
        "epochs_run": len(hist.history["loss"]),
        "best_epoch": int(np.argmax(hist.history["val_accuracy"])) + 1,
        "train_seconds": round(time.time() - t0, 1),
        "val_acc_float": float(max(hist.history["val_accuracy"])),
        "test_acc_float": float((p_te == y_te).mean()),
        "test_recall_float": dict(zip(classes, per_class_recall(y_te, p_te, len(classes)))),
        "recipe": {"lr": LR, "batch": BATCH, "max_epochs": args.epochs, "patience": PATIENCE,
                   "hop_train": HOP_TRAIN, "val_fraction": VAL_FRACTION, "gain": GAIN},
        "collecte": [{"categorie": c, "fichier": n, "minutes": round(d / 60, 2), "clips_train": a, "clips_val": b}
                     for c, n, d, a, b, _ in summary],
        "mots": [{"mot": w, "train": a, "val": b, "variantes": WORD_COPIES} for w, a, b in (words[4] if words else [])],
        "avant": before, "apres": after,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n-> {os.path.relpath(run_dir, ROOT)}/")

    if after["test_kw_acc"] < before["test_kw_acc"] - 0.02:
        print("ATTENTION : les mots-clés de Speech Commands ont perdu plus de 2 points.")
    if args.deployer:
        deploy(run_dir)
    else:
        print(f"Pour l'envoyer sur la carte : python finetune.py --nom {args.nom} --deployer")


if __name__ == "__main__":
    main()
