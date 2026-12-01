"""
PHASE 1 — Entraînement d'UNE architecture avec UNE graine, selon le protocole fixe.

Utilisation :
    python train.py --arch dscnn_xs --seed 0
    python train.py --arch dscnn_xs --seed 1
    ...
Sortie : runs/<arch>_s<seed>/  (model.keras, metrics.json, confusion_matrix.png)
"""
import argparse, json, os, time
import numpy as np
import tensorflow as tf

import models
from plot_confusion import plot_confusion

# ---- recette d'entraînement FIGÉE (identique pour toutes les architectures)
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 8 #Quand le modèle ne progresse pas après 8 epochs, on stope l'entrainement du modèle en cours et conserve le meilleur.


def load_features(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    mean, std = d["mean"], d["std"]
    norm = lambda x: ((x - mean) / std)[..., None].astype(np.float32)
    return ({s: (norm(d[f"x_{s}"]), d[f"y_{s}"]) for s in ("train", "val", "test")},
            meta, mean, std)


def per_class_recall(y, p, n):
    return [float((p[y == c] == c).mean()) if (y == c).any() else None for c in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, help="nom d'architecture de models.py, ou tcnn_v_<w1>_<w2>_d<depth>_k<k>_s<stages>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default="features_v1.npz")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="à ne changer que pour un test rapide")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)           # numpy, python et TensorFlow
    run_dir = os.path.join(args.runs, f"{args.arch}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    data, meta, mean, std = load_features(args.features)
    classes = meta["classes"]
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = data["train"], data["val"], data["test"]
    print(f"données : train {len(y_tr)}, val {len(y_va)}, test {len(y_te)}  ({len(classes)} classes)")

    model = models.build(args.arch, len(classes))
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    t0 = time.time()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs,
                     batch_size=BATCH, verbose=2,
                     callbacks=[tf.keras.callbacks.EarlyStopping(
                         monitor="val_accuracy", patience=PATIENCE, restore_best_weights=True)])
    train_s = time.time() - t0

    # Test : utilisé UNE fois, à la fin
    p_te = model.predict(x_te, verbose=0).argmax(1)
    acc_te = float((p_te == y_te).mean())
    best_ep = int(np.argmax(hist.history["val_accuracy"])) + 1
    cm = tf.math.confusion_matrix(y_te, p_te, num_classes=len(classes)).numpy()

    model.save(os.path.join(run_dir, "model.keras"))
    np.save(os.path.join(run_dir, "confusion_matrix.npy"), cm)
    plot_confusion(cm, classes, os.path.join(run_dir, "confusion_matrix.png"),
                   title=f"Matrice de confusion — {args.arch} (graine {args.seed}, float32)")
    metrics = {
        "arch": args.arch, "seed": args.seed, "features": os.path.basename(args.features),
        "params": int(model.count_params()),
        "epochs_run": len(hist.history["loss"]), "best_epoch": best_ep,
        "train_seconds": round(train_s, 1),
        "val_acc_float": float(max(hist.history["val_accuracy"])),
        "test_acc_float": acc_te,
        "test_recall_float": dict(zip(classes, per_class_recall(y_te, p_te, len(classes)))),
        "recipe": {"lr": LR, "batch": BATCH, "max_epochs": args.epochs, "patience": PATIENCE,
                   "bn_momentum": models.BN_MOMENTUM},
    }
    json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
    print(f"\n{args.arch} graine {args.seed} : val {metrics['val_acc_float'] * 100:.2f} %, "
          f"test {acc_te * 100:.2f} %  ({model.count_params()} paramètres) -> {run_dir}/")


if __name__ == "__main__":
    main()
