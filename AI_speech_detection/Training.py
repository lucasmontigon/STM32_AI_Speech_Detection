"""
Baseline keyword spotting : yes / no / silence / unknown
Entrée : kws_subset.npz (audio + labels) et le zip Speech Commands (pour les bruits de fond)
Sortie (dossier cnn/) : kws_baseline.keras, norm_stats.json, test_samples.npz,
         confusion_matrix.npy, confusion_matrix_float32.png

Utilisation :
    python train.py --npz kws_subset.npz --zip speech_commands.zip
"""
import argparse, io, json, os, zipfile

CNN_DIR = "cnn"          # tout ce que produit l'entraînement
os.makedirs(CNN_DIR, exist_ok=True)
out = lambda name: os.path.join(CNN_DIR, name)
import numpy as np
import scipy.io.wavfile as wav
import tensorflow as tf

from features import mfcc_batch, N_FRAMES, N_MFCC, CLIP_LEN

CLASSES = ["yes", "no", "silence", "unknown"]
SEED = 42
rng = np.random.default_rng(SEED)
tf.random.set_seed(SEED)


# ---------------------------------------------------------------- données
def load_background_noise(zip_path):
    """Lit les longs fichiers de bruit (_background_noise_) dans le zip."""
    noises = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if "_background_noise_" in name and name.endswith(".wav"):
                _, x = wav.read(io.BytesIO(z.read(name)))
                noises.append(x.astype(np.float32) / 32768.0)
    if not noises:
        raise RuntimeError("Aucun fichier _background_noise_ trouvé dans le zip")
    return noises


def random_noise_clip(noises, gain_range):
    """Extrait 1 s au hasard dans un bruit de fond, avec un volume aléatoire."""
    n = noises[rng.integers(len(noises))]
    start = rng.integers(0, len(n) - CLIP_LEN)
    return n[start:start + CLIP_LEN] * rng.uniform(*gain_range)


def make_silence(noises, count):
    """Classe 'silence' : du bruit de fond seul, parfois quasi nul."""
    return np.stack([random_noise_clip(noises, (0.0, 0.5)) for _ in range(count)])


def augment(audio, noises):
    """Décalage temporel ±100 ms + bruit de fond léger (pour le temps réel)."""
    out = np.empty_like(audio)
    for i, a in enumerate(audio):
        shift = rng.integers(-1600, 1601)
        a = np.roll(a, shift)
        if shift > 0:
            a[:shift] = 0
        elif shift < 0:
            a[shift:] = 0
        out[i] = a + random_noise_clip(noises, (0.0, 0.1))
    return np.clip(out, -1.0, 1.0)


def prepare(npz_path, zip_path):
    data = np.load(npz_path)
    audio = data["audio"].astype(np.float32) / 32768.0
    labels = data["labels"]

    # Équilibrage : on limite 'unknown' au nombre moyen d'exemples de yes/no
    n_target = int(np.mean([(labels == c).sum() for c in ("yes", "no")]))
    keep = []
    for c in ("yes", "no", "unknown"):
        idx = np.where(labels == c)[0]
        keep.append(rng.choice(idx, min(len(idx), n_target), replace=False))
    keep = np.concatenate(keep)
    audio, labels = audio[keep], labels[keep]

    # Classe silence fabriquée à partir des bruits de fond
    noises = load_background_noise(zip_path)
    silence = make_silence(noises, n_target)
    audio = np.concatenate([audio, silence])
    labels = np.concatenate([labels, np.array(["silence"] * n_target)])

    y = np.array([CLASSES.index(l) for l in labels], dtype=np.int64)
    return audio, y, noises


def split(audio, y, val=0.1, test=0.1):
    """Découpage aléatoire stratifié 80 / 10 / 10."""
    tr, va, te = [], [], []
    for c in range(len(CLASSES)):
        idx = rng.permutation(np.where(y == c)[0])
        n_te, n_va = int(len(idx) * test), int(len(idx) * val)
        te.append(idx[:n_te]); va.append(idx[n_te:n_te + n_va]); tr.append(idx[n_te + n_va:])
    tr, va, te = map(np.concatenate, (tr, va, te))
    return (audio[tr], y[tr]), (audio[va], y[va]), (audio[te], y[te])


# ---------------------------------------------------------------- modèle
def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(N_FRAMES, N_MFCC, 1)),            # (49, 10, 1)
        tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),    # (49, 10, 8)
        tf.keras.layers.MaxPooling2D(2),                                   # (24, 5, 8)
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),  # (24, 5, 16)
        tf.keras.layers.MaxPooling2D(2),                                   # (12, 2, 16)
        tf.keras.layers.Flatten(),                                         # (384,)
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),         # (4,)
    ])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="kws_subset.npz")
    ap.add_argument("--zip", required=True, help="zip Speech Commands (bruits de fond)")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    print("1) Préparation des données...")
    audio, y, noises = prepare(args.npz, args.zip)
    (a_tr, y_tr), (a_va, y_va), (a_te, y_te) = split(audio, y)

    # Une copie augmentée du jeu d'entraînement (décalage + bruit)
    a_tr = np.concatenate([a_tr, augment(a_tr, noises)])
    y_tr = np.concatenate([y_tr, y_tr])
    for name, yy in (("train", y_tr), ("val", y_va), ("test", y_te)):
        print(f"   {name:5s}: {len(yy):6d} exemples", np.bincount(yy, minlength=4))

    print("2) Calcul des MFCC (quelques minutes)...")
    x_tr, x_va, x_te = mfcc_batch(a_tr), mfcc_batch(a_va), mfcc_batch(a_te)

    # Normalisation : moyenne / écart-type par coefficient, calculés sur le train UNIQUEMENT
    mean = x_tr.mean(axis=(0, 1))
    std = x_tr.std(axis=(0, 1)) + 1e-6
    norm = lambda x: ((x - mean) / std)[..., None].astype(np.float32)   # + canal -> (N, 49, 10, 1)
    x_tr, x_va, x_te = norm(x_tr), norm(x_va), norm(x_te)
    print("   forme d'entrée du modèle :", x_tr.shape[1:])

    print("3) Entraînement...")
    model = build_model()
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(x_tr, y_tr, validation_data=(x_va, y_va),
              epochs=args.epochs, batch_size=64,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_accuracy", patience=5, restore_best_weights=True)])

    print("4) Évaluation sur le jeu de test...")
    _, acc = model.evaluate(x_te, y_te, verbose=0)
    print(f"   précision test : {acc * 100:.1f} %")
    pred = model.predict(x_te, verbose=0).argmax(axis=1)
    cm = tf.math.confusion_matrix(y_te, pred, num_classes=len(CLASSES)).numpy()
    print("   matrice de confusion (lignes = vrai, colonnes = prédit) :", CLASSES)
    print(cm)
    np.save(out("confusion_matrix.npy"), cm)
    from plot_confusion import plot_confusion
    plot_confusion(cm, CLASSES, out("confusion_matrix_float32.png"),
                   title="Matrice de confusion — CNN float32")

    print("5) Sauvegarde...")
    model.save(out("kws_baseline.keras"))
    with open(out("norm_stats.json"), "w") as f:          # à recopier sur le STM32
        json.dump({"classes": CLASSES, "mean": mean.tolist(), "std": std.tolist()}, f, indent=2)
    # Quelques exemples de test (audio brut + MFCC normalisés) pour valider la carte plus tard,
    # et pour calibrer la quantification int8
    sel = rng.choice(len(y_te), 200, replace=False)
    np.savez_compressed(out("test_samples.npz"), audio=a_te[sel], x=x_te[sel], y=y_te[sel])
    print(f"   -> {CNN_DIR}/ : kws_baseline.keras, norm_stats.json, test_samples.npz")


if __name__ == "__main__":
    main()