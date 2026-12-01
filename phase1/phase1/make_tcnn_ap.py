"""
Crée le run tcnn_ap à partir d'un run tcnn déjà entraîné, SANS réentraînement.

tcnn et tcnn_ap calculent la même fonction : seule la moyenne finale est écrite autrement
(MEAN contre AVERAGE_POOL_2D dans le .tflite). Les couches à poids (4 conv + BN, dense)
sont identiques, on recopie donc leurs poids un par un, puis on vérifie que les sorties
float sont les mêmes sur tout le jeu de test.

Utilisation :
    python make_tcnn_ap.py                                  # runs/tcnn_s0 -> runs_ap/tcnn_ap_s0
    python make_tcnn_ap.py --src runs/tcnn_s1 --dst runs_ap/tcnn_ap_s1
Puis :
    python quantize.py --run runs_ap/tcnn_ap_s0
    python bench_board.py --run runs_ap/tcnn_ap_s0 --fw ../../nucleo-kws

Le résultat va dans runs_ap/ et non dans runs/ : summarize.py et make_report.py lisent
runs/, et un run à une seule graine fausserait la synthèse de la phase 1.
"""
import argparse, json, os
import numpy as np
import tensorflow as tf

import models
from train import load_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/tcnn_s0", help="run tcnn entraîné")
    ap.add_argument("--dst", default="runs_ap/tcnn_ap_s0", help="run tcnn_ap à créer")
    ap.add_argument("--features", default="features_v1.npz")
    args = ap.parse_args()

    src = tf.keras.models.load_model(os.path.join(args.src, "model.keras"))
    meta_src = json.load(open(os.path.join(args.src, "metrics.json")))
    if meta_src["arch"] != "tcnn":
        raise SystemExit(f"{args.src} n'est pas un run tcnn ({meta_src['arch']})")
    n_classes = src.output_shape[-1]
    dst = models.build("tcnn_ap", n_classes)

    # 1. Copie des poids, couche à poids par couche à poids, dans l'ordre
    w_src = [l for l in src.layers if l.weights]
    w_dst = [l for l in dst.layers if l.weights]
    if len(w_src) != len(w_dst):
        raise SystemExit(f"nombre de couches à poids différent : {len(w_src)} contre {len(w_dst)}")
    for a, b in zip(w_src, w_dst):
        if type(a) is not type(b) or [w.shape for w in a.get_weights()] != [w.shape for w in b.get_weights()]:
            raise SystemExit(f"couches incompatibles : {a.name} / {b.name}")
        b.set_weights(a.get_weights())
    print(f"poids recopiés : {len(w_src)} couches, {dst.count_params()} paramètres")

    # 2. Vérification : mêmes sorties float sur tout le jeu de test
    data, meta, _, _ = load_features(args.features)
    x_te, y_te = data["test"]
    p_src = src.predict(x_te, verbose=0)
    p_dst = dst.predict(x_te, verbose=0)
    diff = float(np.abs(p_src - p_dst).max())
    same = float((p_src.argmax(1) == p_dst.argmax(1)).mean())
    acc = float((p_dst.argmax(1) == y_te).mean())
    print(f"écart max des probabilités : {diff:.2e}   |   mêmes prédictions : {same * 100:.2f} %")
    if diff > 1e-4 or same < 1.0:
        raise SystemExit("les deux modèles ne calculent pas la même chose : arrêt")

    # 3. Run complet, au même format que train.py, pour quantize.py et bench_board.py
    os.makedirs(args.dst, exist_ok=True)
    dst.save(os.path.join(args.dst, "model.keras"))
    metrics = {k: meta_src[k] for k in ("seed", "features", "epochs_run", "best_epoch",
                                        "val_acc_float", "recipe") if k in meta_src}
    metrics.update({
        "arch": "tcnn_ap",
        "params": int(dst.count_params()),
        "train_seconds": 0.0,
        "test_acc_float": acc,
        "weights_from": args.src,
        "float_max_abs_diff_vs_src": diff,
    })
    json.dump(metrics, open(os.path.join(args.dst, "metrics.json"), "w"), indent=2)
    print(f"précision test float : {acc * 100:.2f} % (tcnn : {meta_src['test_acc_float'] * 100:.2f} %)")
    print(f"-> {args.dst}/  étape suivante : python quantize.py --run {args.dst}")


if __name__ == "__main__":
    main()
