"""
PHASE 1 — Préparation FIGÉE du dataset (12 classes standard), à lancer UNE SEULE FOIS.

Toutes les architectures sont ensuite entraînées et évaluées sur exactement ces données.

  Classes : yes no up down left right on off stop go  + silence + unknown
  Découpage : par LOCUTEUR, règle officielle de Speech Commands
              (validation_list.txt / testing_list.txt si présents dans le zip,
               sinon le même hachage que celui qui a servi à créer ces listes)
  unknown   : autres mots, tirés au hasard : 10 % du nombre de mots-clés de chaque ensemble
  silence   : segments de bruit de fond : 10 % aussi. Chaque fichier de bruit est coupé
              dans le temps (80 / 10 / 10 %) pour qu'aucun bruit ne soit partagé entre ensembles.
  train     : + une copie augmentée (décalage ±100 ms + bruit léger), calculée une fois
  Sortie    : MFCC (49 x 10) NON normalisés + moyenne / écart-type du train

Utilisation :
    python prepare_dataset.py --zip speech_commands_v0.02.zip --out features_v1.npz
"""
import argparse, hashlib, io, json, math, re, zipfile
import numpy as np
import scipy.io.wavfile as wav

from features import mfcc, CLIP_LEN, N_FRAMES, N_MFCC, SAMPLE_RATE, FRAME_LEN, FRAME_STEP, \
    FFT_LEN, N_MEL, F_MIN, F_MAX

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CLASSES = KEYWORDS + ["silence", "unknown"]
SILENCE_PCT, UNKNOWN_PCT = 10, 10
VAL_PCT, TEST_PCT = 10, 10
MAX_NUM_WAVS_PER_CLASS = 2 ** 27 - 1
SHIFT_MAX = 1600                    # ±100 ms
AUG_NOISE_GAIN = (0.0, 0.1)
SILENCE_GAIN = (0.0, 0.5)
NOISE_SPLIT = {"train": (0.0, 0.8), "val": (0.8, 0.9), "test": (0.9, 1.0)}


def which_set(filename):
    """Règle officielle (Warden 2018) : hachage du nom du locuteur, avant '_nohash_'."""
    base = filename.split("/")[-1]
    speaker = re.sub(r"_nohash_.*$", "", base)
    h = int(hashlib.sha1(speaker.encode()).hexdigest(), 16)
    pct = (h % (MAX_NUM_WAVS_PER_CLASS + 1)) * (100.0 / MAX_NUM_WAVS_PER_CLASS)
    if pct < VAL_PCT:
        return "val"
    if pct < VAL_PCT + TEST_PCT:
        return "test"
    return "train"


def read_wav(z, name):
    _, x = wav.read(io.BytesIO(z.read(name)))
    x = x.astype(np.float32) / 32768.0
    return np.pad(x, (0, max(0, CLIP_LEN - len(x))))[:CLIP_LEN]


def index_zip(z):
    """Retourne {split: {mot: [chemins]}}, la liste des bruits et la méthode de découpage."""
    names = [n for n in z.namelist() if n.endswith(".wav")]
    noise = [n for n in names if "/_background_noise_/" in "/" + n]
    speech = [n for n in names if n not in set(noise)]

    def short(n):                                   # "mot/fichier.wav"
        return "/".join(n.split("/")[-2:])

    lists = {}
    for n in z.namelist():
        for key, split in (("validation_list.txt", "val"), ("testing_list.txt", "test")):
            if n.endswith(key):
                lists[split] = set(z.read(n).decode().split())
    method = "listes officielles" if len(lists) == 2 else "hachage officiel"

    index = {s: {} for s in ("train", "val", "test")}
    for n in speech:
        s = short(n)
        if len(lists) == 2:
            split = "val" if s in lists["val"] else "test" if s in lists["test"] else "train"
        else:
            split = which_set(s)
        index[split].setdefault(s.split("/")[0], []).append(n)
    return index, noise, method


def noise_pools(z, noise_names):
    pools = {s: [] for s in NOISE_SPLIT}
    for n in sorted(noise_names):
        _, x = wav.read(io.BytesIO(z.read(n)))
        x = x.astype(np.float32) / 32768.0
        if x.ndim > 1:
            x = x[:, 0]
        for s, (a, b) in NOISE_SPLIT.items():
            seg = x[int(a * len(x)):int(b * len(x))]
            if len(seg) > CLIP_LEN:
                pools[s].append(seg)
    for s, p in pools.items():
        if not p:
            raise RuntimeError(f"Aucun segment de bruit de fond pour l'ensemble {s}")
    return pools


def noise_clip(rng, pool, gain):
    n = pool[rng.integers(len(pool))]
    start = rng.integers(0, len(n) - CLIP_LEN)
    return n[start:start + CLIP_LEN] * rng.uniform(*gain)


def augment(rng, x, pool):
    shift = int(rng.integers(-SHIFT_MAX, SHIFT_MAX + 1))
    y = np.roll(x, shift)
    if shift > 0:
        y[:shift] = 0
    elif shift < 0:
        y[shift:] = 0
    return np.clip(y + noise_clip(rng, pool, AUG_NOISE_GAIN), -1.0, 1.0)


def build_split(z, rng, split, words, pool, n_audio_keep=0):
    kw_files = [(f, CLASSES.index(w)) for w in KEYWORDS for f in sorted(words.get(w, []))]
    unk_all = sorted(f for w, fs in words.items() if w not in KEYWORDS for f in fs)
    n_kw = len(kw_files)
    n_extra = math.ceil(n_kw * UNKNOWN_PCT / 100)
    unk = [unk_all[i] for i in rng.permutation(len(unk_all))[:n_extra]]
    items = kw_files + [(f, CLASSES.index("unknown")) for f in unk]
    n_sil = math.ceil(n_kw * SILENCE_PCT / 100)

    feats, labels, audio_keep = [], [], []
    order = rng.permutation(len(items))
    for k, i in enumerate(order):
        f, y = items[i]
        x = read_wav(z, f)
        feats.append(mfcc(x)); labels.append(y)
        if split == "train":
            feats.append(mfcc(augment(rng, x, pool))); labels.append(y)
        if len(audio_keep) < n_audio_keep:
            audio_keep.append(((x * 32767).astype(np.int16), y))
        if (k + 1) % 2000 == 0:
            print(f"   {split}: {k + 1}/{len(items)}")
    for _ in range(n_sil * (2 if split == "train" else 1)):
        feats.append(mfcc(noise_clip(rng, pool, SILENCE_GAIN))); labels.append(CLASSES.index("silence"))

    x = np.stack(feats).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    p = rng.permutation(len(y))
    counts = {"mots-clés": n_kw, "unknown": len(unk), "silence": n_sil}
    keep = None
    if audio_keep:
        keep = (np.stack([a for a, _ in audio_keep]), np.array([l for _, l in audio_keep]))
    return x[p], y[p], counts, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="features_v1.npz")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    with zipfile.ZipFile(args.zip) as z:
        print("1) Indexation du zip...")
        index, noise_names, method = index_zip(z)
        missing = [w for w in KEYWORDS if w not in index["train"]]
        if missing:
            raise RuntimeError(f"Mots-clés absents du zip : {missing}")
        print(f"   découpage : {method}")
        pools = noise_pools(z, noise_names)

        data, meta_counts = {}, {}
        for split in ("train", "val", "test"):
            print(f"2) MFCC de l'ensemble {split}...")
            x, y, counts, audio = build_split(z, rng, split, index[split], pools[split],
                                              n_audio_keep=50 if split == "test" else 0)
            data[split] = (x, y)
            meta_counts[split] = {**counts, "total (avec augmentation)": int(len(y))}
            if audio is not None:
                test_audio = audio
            print(f"   {split}: {len(y)} exemples", np.bincount(y, minlength=len(CLASSES)).tolist())

    mean = data["train"][0].mean(axis=(0, 1))
    std = data["train"][0].std(axis=(0, 1)) + 1e-6
    meta = {
        "version": 1, "classes": CLASSES, "seed": args.seed, "split": method,
        "counts": meta_counts,
        "mfcc": {"sample_rate": SAMPLE_RATE, "clip_len": CLIP_LEN, "frame_len": FRAME_LEN,
                 "frame_step": FRAME_STEP, "fft_len": FFT_LEN, "n_mel": N_MEL,
                 "f_min": F_MIN, "f_max": F_MAX, "n_mfcc": N_MFCC, "n_frames": N_FRAMES},
        "augmentation": {"shift_max_samples": SHIFT_MAX, "noise_gain": AUG_NOISE_GAIN},
    }
    np.savez(args.out,
             x_train=data["train"][0], y_train=data["train"][1],
             x_val=data["val"][0], y_val=data["val"][1],
             x_test=data["test"][0], y_test=data["test"][1],
             mean=mean.astype(np.float32), std=std.astype(np.float32),
             test_audio=test_audio[0], test_audio_labels=test_audio[1],   # pour la phase 3
             meta=json.dumps(meta))
    json.dump(meta, open(args.out.replace(".npz", "_meta.json"), "w"), indent=2, ensure_ascii=False)
    print(f"3) -> {args.out}")


if __name__ == "__main__":
    main()
