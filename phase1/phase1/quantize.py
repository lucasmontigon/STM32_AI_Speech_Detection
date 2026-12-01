"""
PHASE 1 — Quantification int8 d'un run (protocole fixe, aucun réentraînement).

Utilisation :
    python quantize.py --run runs/dscnn_xs_s0
Lit    : <run>/model.keras, features_v1.npz
Écrit  : <run>/model_int8.tflite, model_float32.tflite, quant_params.json,
         board_test_vectors.npz, confusion_matrix_int8.png ; complète <run>/metrics.json
"""
import argparse, json, os
import numpy as np
import tensorflow as tf

from train import load_features, per_class_recall
from plot_confusion import plot_confusion
from export_to_c import layer_macs

N_CALIB = 300          # calibration : exemples du jeu d'ENTRAÎNEMENT, tirage figé
CALIB_SEED = 0
N_BOARD = 20           # vecteurs de test envoyés à la carte
BOARD_SEED = 1


def fixed_batch(model):
    """Lot de 1 figé : supprime les opérations SHAPE / STRIDED_SLICE / PACK du graphe."""
    inp = tf.keras.Input(shape=model.input_shape[1:], batch_size=1)
    return tf.keras.Model(inp, model(inp))


def convert(model, x_calib):
    model = fixed_batch(model)
    float_tflite = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([x_calib[i:i + 1]] for i in range(len(x_calib)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return float_tflite, conv.convert()


def run_int8(tflite_bytes, x):
    """Noyaux de RÉFÉRENCE : mêmes arrondis que TFLite Micro / CMSIS-NN sur la carte."""
    it = tf.lite.Interpreter(model_content=tflite_bytes,
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    q_in = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
    q_out = np.empty((len(x), out["shape"][-1]), dtype=np.int8)
    for i in range(len(x)):
        it.set_tensor(inp["index"], q_in[i:i + 1])
        it.invoke()
        q_out[i] = it.get_tensor(out["index"])[0]
    params = {"input": {"scale": float(in_scale), "zero_point": int(in_zp)},
              "output": {"scale": float(out_scale), "zero_point": int(out_zp)}}
    return q_in, q_out, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="dossier runs/<arch>_s<seed>")
    ap.add_argument("--features", default="features_v1.npz")
    args = ap.parse_args()
    R = lambda f: os.path.join(args.run, f)

    data, meta, _, _ = load_features(args.features)
    classes = meta["classes"]
    x_tr, _ = data["train"]
    x_te, y_te = data["test"]
    metrics = json.load(open(R("metrics.json")))

    model = tf.keras.models.load_model(R("model.keras"))
    x_calib = x_tr[np.random.default_rng(CALIB_SEED).choice(len(x_tr), N_CALIB, replace=False)]
    float_tflite, int8_tflite = convert(model, x_calib)
    open(R("model_float32.tflite"), "wb").write(float_tflite)
    open(R("model_int8.tflite"), "wb").write(int8_tflite)

    p_float = model.predict(x_te, verbose=0).argmax(1)
    q_in, q_out, params = run_int8(int8_tflite, x_te)
    p_int8 = q_out.argmax(1)
    acc_f, acc_q = float((p_float == y_te).mean()), float((p_int8 == y_te).mean())

    params["classes"] = classes
    json.dump(params, open(R("quant_params.json"), "w"), indent=2)
    sel = np.random.default_rng(BOARD_SEED).choice(len(y_te), N_BOARD, replace=False)
    np.savez_compressed(R("board_test_vectors.npz"), mfcc_norm=x_te[sel], input_int8=q_in[sel],
                        output_int8=q_out[sel], label=y_te[sel])
    cm = tf.math.confusion_matrix(y_te, p_int8, num_classes=len(classes)).numpy()
    plot_confusion(cm, classes, R("confusion_matrix_int8.png"),
                   title=f"Matrice de confusion — {metrics['arch']} (graine {metrics['seed']}, int8)")

    metrics.update({
        "test_acc_int8": acc_q,
        "test_recall_int8": dict(zip(classes, per_class_recall(y_te, p_int8, len(classes)))),
        "int8_float_agreement": float((p_int8 == p_float).mean()),
        "tflite_int8_bytes": len(int8_tflite),
        "tflite_float32_bytes": len(float_tflite),
        "macs": int(sum(m for _, _, m in layer_macs(R("model_int8.tflite")))),
    })
    json.dump(metrics, open(R("metrics.json"), "w"), indent=2)

    print(f"{metrics['arch']} graine {metrics['seed']}")
    print(f"   précision test : float32 {acc_f * 100:.2f} %  |  int8 {acc_q * 100:.2f} %  "
          f"({(acc_q - acc_f) * 100:+.2f} pt)")
    print(f"   mêmes prédictions float/int8 : {metrics['int8_float_agreement'] * 100:.1f} %")
    print(f"   taille : {len(float_tflite)} -> {len(int8_tflite)} octets  |  {metrics['macs']} MACs")
    if abs(acc_f - metrics["test_acc_float"]) > 1e-9:
        print("   ATTENTION : précision float différente de celle de l'entraînement !")


if __name__ == "__main__":
    main()
