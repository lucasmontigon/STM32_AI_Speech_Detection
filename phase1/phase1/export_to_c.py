"""
Convertit le modèle int8 et les vecteurs de test en fichiers C pour le firmware.

Entrées : model_int8.tflite, board_test_vectors.npz, quant_params.json (d'un run)
Sorties (dans --out, par défaut ../../nucleo-kws/generated) :
  model_data.cc / model_data.h   le fichier .tflite sous forme de tableau d'octets
  test_vectors.h                 entrées int8, sorties attendues, étiquettes, nom du run
  layer_info.h                   opération, forme et MACs de chaque couche (profilage)

Utilisation :
    python export_to_c.py --run runs/dscnn_xs_s0 --out "../../nucleo-kws/generated"
"""
import argparse, json, os
import numpy as np


def c_bytes(data, per_line=16):
    lines = []
    for i in range(0, len(data), per_line):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + per_line]) + ",")
    return "\n".join(lines)


def c_int8_rows(arr, per_line=20):
    out = []
    for row in arr:
        flat = row.reshape(-1)
        chunks = [", ".join(f"{int(v):4d}" for v in flat[i:i + per_line])
                  for i in range(0, len(flat), per_line)]
        out.append("  {\n    " + ",\n    ".join(chunks) + "\n  },")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="dossier runs/<arch>_s<seed> (remplace les 3 options suivantes)")
    ap.add_argument("--model", default="kws_int8.tflite")
    ap.add_argument("--vectors", default="board_test_vectors.npz")
    ap.add_argument("--params", default="quant_params.json")
    ap.add_argument("--out", default="../../nucleo-kws/generated")
    args = ap.parse_args()
    if args.run:
        args.model = os.path.join(args.run, "model_int8.tflite")
        args.vectors = os.path.join(args.run, "board_test_vectors.npz")
        args.params = os.path.join(args.run, "quant_params.json")
    run_name = os.path.basename(os.path.normpath(args.run)) if args.run else "kws"
    export(args.model, args.vectors, args.params, args.out, run_name, verbose=True)


def export(model_path, vectors_path, params_path, out, run_name="kws", verbose=False):
    """Écrit les fichiers C ; renvoie la liste des couches (opération, description, MACs)."""
    args = argparse.Namespace(model=model_path, vectors=vectors_path, params=params_path, out=out)
    os.makedirs(args.out, exist_ok=True)

    model = open(args.model, "rb").read()
    params = json.load(open(args.params))
    v = np.load(args.vectors)
    x, y_exp, labels = v["input_int8"], v["output_int8"], v["label"]
    n, in_len, out_len = len(x), int(np.prod(x.shape[1:])), y_exp.shape[1]
    classes = params["classes"]

    with open(os.path.join(args.out, "model_data.h"), "w") as f:
        f.write("// Généré par export_to_c.py — ne pas modifier à la main\n#pragma once\n\n"
                "extern const unsigned char g_kws_model[];\n"
                "extern const unsigned int g_kws_model_len;\n")

    with open(os.path.join(args.out, "model_data.cc"), "w") as f:
        f.write("// Généré par export_to_c.py — ne pas modifier à la main\n"
                '#include "model_data.h"\n\n'
                "// Aligné sur 16 octets : exigé par TFLite Micro\n"
                f"alignas(16) const unsigned char g_kws_model[] = {{\n{c_bytes(model)}\n}};\n"
                f"const unsigned int g_kws_model_len = {len(model)};\n")

    with open(os.path.join(args.out, "test_vectors.h"), "w") as f:
        f.write("// Généré par export_to_c.py — ne pas modifier à la main\n#pragma once\n"
                "#include <stdint.h>\n\n"
                f'#define KWS_RUN_NAME    "{run_name}"\n'
                f"#define KWS_NUM_TESTS   {n}\n"
                f"#define KWS_INPUT_LEN   {in_len}   // 49 x 10 MFCC quantifiés\n"
                f"#define KWS_NUM_CLASSES {out_len}\n\n"
                "// Paramètres de quantification attendus (vérifiés au démarrage)\n"
                f"#define KWS_IN_SCALE_X1E6   {round(params['input']['scale'] * 1e6)}\n"
                f"#define KWS_IN_ZERO_POINT   {params['input']['zero_point']}\n\n"
                "static const char* const kws_class_names[KWS_NUM_CLASSES] = { "
                + ", ".join(f'"{c}"' for c in classes) + " };\n\n"
                f"static const int8_t kws_test_inputs[KWS_NUM_TESTS][KWS_INPUT_LEN] = {{\n"
                f"{c_int8_rows(x)}\n}};\n\n"
                "// Sorties int8 calculées sur PC (noyaux de référence)\n"
                f"static const int8_t kws_test_expected[KWS_NUM_TESTS][KWS_NUM_CLASSES] = {{\n"
                f"{c_int8_rows(y_exp, per_line=out_len)}\n}};\n\n"
                f"static const uint8_t kws_test_labels[KWS_NUM_TESTS] = {{ "
                + ", ".join(str(int(l)) for l in labels) + " };\n")

    # Description des couches (ordre d'exécution) + nombre de MACs, pour le profilage sur la carte
    layers = layer_macs(args.model)
    with open(os.path.join(args.out, "layer_info.h"), "w") as f:
        f.write("// Généré par export_to_c.py — ne pas modifier à la main\n#pragma once\n"
                "#include <stdint.h>\n\n"
                f"#define KWS_NUM_LAYERS {len(layers)}\n\n"
                "// Opération TFLite et nombre de multiplications-additions (MACs), dans l'ordre d'exécution\n"
                "static const char* const kws_layer_ops[KWS_NUM_LAYERS] = {\n"
                + "".join(f'  "{op}",\n' for op, _, _ in layers) + "};\n\n"
                "static const char* const kws_layer_desc[KWS_NUM_LAYERS] = {\n"
                + "".join(f'  "{desc}",\n' for _, desc, _ in layers) + "};\n\n"
                "static const uint32_t kws_layer_macs[KWS_NUM_LAYERS] = {\n"
                + "".join(f"  {macs},\n" for _, _, macs in layers) + "};\n")

    if verbose:
        print(f"{run_name} : modèle {len(model)} octets, {n} vecteurs de test -> {args.out}/")
        print("couches :")
        for i, (op, desc, macs) in enumerate(layers):
            print(f"   {i:2d}  {op:18s} {desc:22s} {macs:9d} MACs")
        print(f"   total : {sum(m for _, _, m in layers)} MACs")
    return layers


def layer_macs(model_path):
    """Liste (opération, description des formes, MACs) pour chaque couche du modèle."""
    import tensorflow as tf
    it = tf.lite.Interpreter(   # noyaux de référence : pas de délégué XNNPACK qui fusionnerait des couches
        model_path=model_path,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    shapes = {t["index"]: list(t["shape"]) for t in it.get_tensor_details()}
    layers = []
    for op in it._get_ops_details():
        name = op["op_name"]
        ins = [shapes[i] for i in op["inputs"] if i >= 0]
        out = shapes[op["outputs"][0]]
        macs, desc = 0, "x".join(map(str, out[1:]))
        if name == "CONV_2D":                  # poids : [C_out, Kh, Kw, C_in]
            co, kh, kw, ci = ins[1]
            macs = out[1] * out[2] * co * kh * kw * ci
            desc = f"{kh}x{kw}, {ci}->{co} ch"
        elif name == "DEPTHWISE_CONV_2D":      # poids : [1, Kh, Kw, C_out]
            _, kh, kw, co = ins[1]
            macs = out[1] * out[2] * co * kh * kw
            desc = f"dw {kh}x{kw}, {co} ch"
        elif name == "FULLY_CONNECTED":        # poids : [N_out, N_in]
            no, ni = ins[1]
            macs = no * ni
            desc = f"{ni}->{no}"
        layers.append((name, desc, int(macs)))
    return layers


if __name__ == "__main__":
    main()
