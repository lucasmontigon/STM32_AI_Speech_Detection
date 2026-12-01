"""
Quantification int8 post-entraînement du modèle KWS (aucun réentraînement).

Entrées : kws_baseline.keras, norm_stats.json, kws_subset.npz, zip Speech Commands
Sorties :
  kws_float32.tflite        modèle float (référence, pour comparer les tailles)
  kws_int8.tflite           modèle int8 complet (entrée et sortie int8) -> pour le STM32
  quant_params.json         échelle / zero_point de l'entrée et de la sortie (à recopier sur la carte)
  board_test_vectors.npz    quelques exemples de test + sorties attendues (pour valider la carte)
  comparison/               matrices de confusion float32 et int8, image de comparaison, .npz

Utilisation :
    python quantize.py --zip speech_commands.zip
    python quantize.py --zip speech_commands.zip --train Training.py   # si ton script a un autre nom
"""
import argparse, importlib.util, json, os
import numpy as np
import tensorflow as tf

from features import mfcc_batch

N_CALIB = 300          # exemples de calibration (pris dans le jeu d'ENTRAÎNEMENT)
N_BOARD = 20           # exemples sauvegardés pour tester la carte
COMPARISON_DIR = "comparison"   # matrices de confusion float32 / int8 + comparaison


def load_train_module(path):
    """Importe le script d'entraînement pour réutiliser EXACTEMENT la même préparation des données."""
    spec = importlib.util.spec_from_file_location("kws_train", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # remet le générateur aléatoire à la même graine
    return mod


def rebuild_sets(train_mod, npz, zip_path, mean, std):
    """
    Refait la préparation et le découpage avec la même graine que l'entraînement :
    on retrouve donc le même jeu de test. La calibration vient du jeu d'entraînement.
    """
    audio, y, _ = train_mod.prepare(npz, zip_path)
    (a_tr, y_tr), _, (a_te, y_te) = train_mod.split(audio, y)

    norm = lambda x: ((x - mean) / std)[..., None].astype(np.float32)
    calib_idx = np.random.default_rng(0).choice(len(y_tr), N_CALIB, replace=False)
    x_calib = norm(mfcc_batch(a_tr[calib_idx]))
    x_te = norm(mfcc_batch(a_te))
    return x_calib, x_te, a_te, y_te


def fixed_batch(model):
    """Même réseau, mais avec un lot de taille 1 figé : la carte traite un exemple à la fois.
    Sans ça, le convertisseur ajoute des opérations SHAPE/STRIDED_SLICE/PACK inutiles."""
    inp = tf.keras.Input(shape=model.input_shape[1:], batch_size=1)
    return tf.keras.Model(inp, model(inp))


def convert(model, x_calib):
    model = fixed_batch(model)

    # Modèle float32 : simple conversion, pour comparer
    float_tflite = tf.lite.TFLiteConverter.from_keras_model(model).convert()

    # Modèle int8 : poids ET activations en int8, entrée et sortie comprises
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset():           # calibration : on observe, on n'apprend rien
        for i in range(len(x_calib)):
            yield [x_calib[i:i + 1]]

    conv.representative_dataset = representative_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return float_tflite, conv.convert()


def run_int8(tflite_bytes, x):
    """Exécute le modèle int8 sur PC, comme le fera la carte.
    Noyaux de RÉFÉRENCE (pas XNNPACK) : mêmes arrondis que TFLite Micro / CMSIS-NN,
    donc les sorties attendues pourront être comparées à l'octet près sur la carte."""
    it = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]

    q_in = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)   # float -> int8
    q_out = np.empty((len(x), out["shape"][-1]), dtype=np.int8)
    for i in range(len(x)):
        it.set_tensor(inp["index"], q_in[i:i + 1])
        it.invoke()
        q_out[i] = it.get_tensor(out["index"])[0]

    params = {"input": {"scale": float(in_scale), "zero_point": int(in_zp),
                        "shape": [int(s) for s in inp["shape"]]},
              "output": {"scale": float(out_scale), "zero_point": int(out_zp),
                         "shape": [int(s) for s in out["shape"]]}}
    return q_in, q_out, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn/kws_baseline.keras")
    ap.add_argument("--stats", default="cnn/norm_stats.json")
    ap.add_argument("--npz", default="kws_subset.npz")
    ap.add_argument("--zip", required=True, help="zip Speech Commands (bruits de fond)")
    ap.add_argument("--train", default="train.py", help="script d'entraînement utilisé")
    args = ap.parse_args()

    stats = json.load(open(args.stats))
    classes = stats["classes"]
    mean, std = np.array(stats["mean"], np.float32), np.array(stats["std"], np.float32)

    print("1) Reconstruction des jeux de données (même graine que l'entraînement)...")
    x_calib, x_te, a_te, y_te = rebuild_sets(load_train_module(args.train),
                                             args.npz, args.zip, mean, std)
    print(f"   calibration : {len(x_calib)} exemples  |  test : {len(x_te)} exemples")

    print("2) Évaluation du modèle float32 (référence)...")
    model = tf.keras.models.load_model(args.model)
    p_float = model.predict(x_te, verbose=0).argmax(1)
    acc_float = (p_float == y_te).mean()
    print(f"   précision float32 : {acc_float * 100:.1f} %  "
          f"(doit être identique à celle affichée par l'entraînement)")

    print("3) Conversion et calibration int8...")
    float_tflite, int8_tflite = convert(model, x_calib)
    open("kws_float32.tflite", "wb").write(float_tflite)
    open("kws_int8.tflite", "wb").write(int8_tflite)

    print("4) Évaluation du modèle int8...")
    q_in, q_out, params = run_int8(int8_tflite, x_te)
    p_int8 = q_out.argmax(1)
    acc_int8 = (p_int8 == y_te).mean()
    agree = (p_int8 == p_float).mean()

    print("\n================ RÉSULTATS ================")
    print(f"{'':22s}{'float32':>10s}{'int8':>10s}")
    print(f"{'taille du fichier':22s}{len(float_tflite) / 1024:>8.1f} Ko{len(int8_tflite) / 1024:>8.1f} Ko")
    print(f"{'précision test':22s}{acc_float * 100:>9.1f} %{acc_int8 * 100:>9.1f} %")
    print(f"écart de précision : {(acc_int8 - acc_float) * 100:+.1f} point(s)")
    print(f"mêmes prédictions float/int8 : {agree * 100:.1f} % des exemples")
    print("\nrappel par classe (int8) :")
    for c, name in enumerate(classes):
        m = y_te == c
        if m.any():
            print(f"   {name:8s} {(p_int8[m] == c).mean() * 100:5.1f} %")
    print("\nparamètres de quantification (à recopier sur la carte) :")
    print(f"   entrée : scale = {params['input']['scale']:.6f}, zero_point = {params['input']['zero_point']}")
    print(f"   sortie : scale = {params['output']['scale']:.6f}, zero_point = {params['output']['zero_point']}")

    print("\n5) Sauvegarde...")
    params["classes"] = classes
    json.dump(params, open("quant_params.json", "w"), indent=2)

    sel = np.random.default_rng(1).choice(len(y_te), N_BOARD, replace=False)
    np.savez_compressed("board_test_vectors.npz",
                        audio=a_te[sel],             # audio brut (float, [-1, 1])
                        mfcc_norm=x_te[sel],          # MFCC normalisés (float)
                        input_int8=q_in[sel],         # ce que la carte doit donner au réseau
                        output_int8=q_out[sel],       # ce que la carte doit obtenir
                        label=y_te[sel])

    print("\n6) Comparaison float32 / int8...")
    n = len(classes)
    cm_float = tf.math.confusion_matrix(y_te, p_float, num_classes=n).numpy()
    cm_int8 = tf.math.confusion_matrix(y_te, p_int8, num_classes=n).numpy()
    os.makedirs(COMPARISON_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(COMPARISON_DIR, "confusion_matrices.npz"),
                        float32=cm_float, int8=cm_int8, classes=np.array(classes))
    from plot_confusion import plot_confusion, plot_comparison
    plot_confusion(cm_float, classes, os.path.join(COMPARISON_DIR, "confusion_matrix_float32.png"),
                   title="Matrice de confusion — modèle float32")
    plot_confusion(cm_int8, classes, os.path.join(COMPARISON_DIR, "confusion_matrix_int8.png"),
                   title="Matrice de confusion — modèle int8")
    plot_comparison(cm_float, cm_int8, classes,
                    os.path.join(COMPARISON_DIR, "confusion_matrix_comparison.png"))
    print(f"   -> kws_float32.tflite, kws_int8.tflite, quant_params.json, board_test_vectors.npz")
    print(f"   -> {COMPARISON_DIR}/ : confusion_matrices.npz, confusion_matrix_float32.png,")
    print("      confusion_matrix_int8.png, confusion_matrix_comparison.png")


if __name__ == "__main__":
    main()