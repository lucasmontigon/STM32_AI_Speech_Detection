"""
PHASE 3 — Génère, à partir du code Python de référence, tout ce dont le C a besoin pour calculer
les MFCC sur la carte EXACTEMENT comme pendant l'entraînement.

Les tables sont calculées par features.py lui-même (fenêtre, filtres mel) : le C ne peut pas
diverger du Python, il ne fait que les relire.

Entrées :
    ../phase1/phase1/features.py              calcul de référence des MFCC
    ../phase1/phase1/features_v1.npz          moyenne / écart-type du train + 50 clips audio du test
    <run>/model_int8.tflite, quant_params.json   modèle déployé (échelle de l'entrée int8)

Sorties :
    ../nucleo-kws/generated/mfcc_tables.h     fenêtre, filtres mel (creux), DCT, normalisation, quantification
    ../nucleo-kws/generated/audio_clips.h     N clips pour la carte + entrée int8 et sortie attendues (PC)
    host/clips_all.h                          les 50 clips + MFCC float attendus, pour le test sur PC

Utilisation :
    python gen_mfcc_data.py --run ../phase1/phase1/runs_v/tcnn_v_32_48_d2_k5_s2_s0
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "..", "phase1", "phase1")
sys.path.insert(0, P1)
import features as F                                                  # noqa: E402


def c_float(v):
    """Littéral float C valide : 0 -> 0.0f, 1e-06 -> 1e-06f."""
    t = f"{float(v):.9g}"
    if not any(ch in t for ch in ".en"):
        t += ".0"
    return t + "f"


def c_array(name, arr, ctype, per_line=12, fmt=None):
    arr = np.asarray(arr).ravel()
    if fmt is None:
        fmt = c_float if ctype == "float" else (lambda v: str(int(v)))
    lines = []
    for i in range(0, len(arr), per_line):
        lines.append("    " + ", ".join(fmt(v) for v in arr[i:i + per_line]) + ",")
    return f"static const {ctype} {name}[{len(arr)}] = {{\n" + "\n".join(lines) + "\n};\n"


def sparse_mel(fb):
    """Filtres mel (N_BINS, N_MEL) -> pour chaque filtre : première case non nulle, nombre de cases,
    et les poids à la suite dans un seul tableau. Les filtres font ~5 à 25 cases sur 513."""
    start, length, weights = [], [], []
    for m in range(fb.shape[1]):
        nz = np.nonzero(fb[:, m])[0]
        a, b = int(nz[0]), int(nz[-1]) + 1
        start.append(a); length.append(b - a); weights.extend(fb[a:b, m])
    return np.array(start), np.array(length), np.array(weights, np.float32)


def dct_matrix():
    """DCT-II orthonormée, comme scipy.fft.dct(type=2, norm='ortho'), 10 premiers coefficients."""
    n = F.N_MEL
    k = np.arange(F.N_MFCC)[:, None]
    m = np.arange(n)[None, :]
    d = np.sqrt(2.0 / n) * np.cos(np.pi * k * (2 * m + 1) / (2 * n))
    d[0] /= np.sqrt(2.0)
    return d.astype(np.float32)


def quantize(mfcc_f32, mean, std, scale, zp):
    """Exactement comme train.load_features puis quantize.py."""
    v = ((mfcc_f32 - mean) / std).astype(np.float32)
    return np.clip(np.round(v / scale + zp), -128, 127).astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="dossier du run déployé (model_int8.tflite, quant_params.json)")
    ap.add_argument("--features", default=os.path.join(P1, "features_v1.npz"))
    ap.add_argument("--fw", default=os.path.join(HERE, "..", "nucleo-kws"))
    ap.add_argument("--n-board", type=int, default=8, help="clips embarqués dans la flash (32 Ko chacun)")
    args = ap.parse_args()

    d = np.load(args.features)
    mean, std = d["mean"].astype(np.float32), d["std"].astype(np.float32)
    audio, labels = d["test_audio"], d["test_audio_labels"]
    classes = json.loads(str(d["meta"]))["classes"]
    qp = json.load(open(os.path.join(args.run, "quant_params.json")))
    scale, zp = qp["input"]["scale"], qp["input"]["zero_point"]

    # Vérification : la DCT en matrice donne bien la DCT de scipy utilisée à l'entraînement
    from scipy.fft import dct
    t = np.random.default_rng(0).normal(size=(5, F.N_MEL))
    assert np.allclose(t @ dct_matrix().T.astype(np.float64), dct(t, type=2, norm="ortho")[:, :F.N_MFCC], atol=1e-5)

    # Référence : MFCC du Python d'entraînement, entrée int8, sortie du modèle sur PC
    import tensorflow as tf
    # Noyaux de référence, comme quantize.py et export_to_c.py : le délégué XNNPACK (par défaut)
    # arrondit parfois autrement (±1 sur une sortie int8) que CMSIS-NN et les noyaux de référence.
    it = tf.lite.Interpreter(model_path=os.path.join(args.run, "model_int8.tflite"),
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    i_det, o_det = it.get_input_details()[0], it.get_output_details()[0]
    ref_f, ref_q, ref_out = [], [], []
    for a in audio:
        m = F.mfcc(a)                                     # int16 -> /32768, comme sur la carte
        q = quantize(m, mean, std, scale, zp)
        it.set_tensor(i_det["index"], q.reshape(i_det["shape"]))
        it.invoke()
        ref_f.append(m); ref_q.append(q); ref_out.append(it.get_tensor(o_det["index"]).ravel())
    ref_f, ref_q, ref_out = np.array(ref_f), np.array(ref_q), np.array(ref_out)
    acc = float((ref_out.argmax(1) == labels).mean())

    # ---------- mfcc_tables.h
    start, length, weights = sparse_mel(F.MEL_FB)
    tab = [
        "/* Généré par phase3/gen_mfcc_data.py à partir de features.py : NE PAS MODIFIER À LA MAIN. */",
        "#pragma once", "#include <stdint.h>", "",
        f"#define MFCC_SAMPLE_RATE {F.SAMPLE_RATE}",
        f"#define MFCC_CLIP_LEN    {F.CLIP_LEN}",
        f"#define MFCC_FRAME_LEN   {F.FRAME_LEN}",
        f"#define MFCC_FRAME_STEP  {F.FRAME_STEP}",
        f"#define MFCC_N_FRAMES    {F.N_FRAMES}",
        f"#define MFCC_FFT_LEN     {F.FFT_LEN}",
        f"#define MFCC_N_MEL       {F.N_MEL}",
        f"#define MFCC_N_COEF      {F.N_MFCC}",
        f"#define MFCC_LOG_EPS     {c_float(F.LOG_EPS)}",
        f"#define MFCC_BIN_MAX     {int((start + length).max())}   /* dernière case FFT utile + 1 */",
        f"#define MFCC_N_WEIGHTS   {len(weights)}",
        f"#define MFCC_IN_SCALE    {c_float(scale)}   /* entrée int8 du modèle : {os.path.basename(os.path.normpath(args.run))} */",
        f"#define MFCC_IN_ZP       {zp}", "",
        "/* Fenêtre de Hann périodique (features.hann_window) */",
        c_array("mfcc_window", F.WINDOW, "float", 8),
        "/* Filtres mel triangulaires, stockés creux : filtre m = cases [start, start + len) */",
        c_array("mfcc_mel_start", start, "uint16_t", 20),
        c_array("mfcc_mel_len", length, "uint8_t", 20),
        c_array("mfcc_mel_weights", weights, "float", 8),
        "/* DCT-II orthonormée, 10 x 40, ligne k = coefficient k */",
        c_array("mfcc_dct", dct_matrix(), "float", 8),
        "/* Normalisation du train : (mfcc - mean) / std */",
        c_array("mfcc_mean", mean, "float", 10),
        c_array("mfcc_std", std, "float", 10),
    ]
    os.makedirs(os.path.join(args.fw, "generated"), exist_ok=True)
    open(os.path.join(args.fw, "generated", "mfcc_tables.h"), "w").write("\n".join(tab) + "\n")

    # ---------- audio_clips.h (carte) : un clip de chaque classe d'abord, pour varier
    order, seen = [], set()
    for i, l in enumerate(labels):
        if l not in seen:
            order.append(i); seen.add(l)
    order += [i for i in range(len(labels)) if i not in order]
    sel = order[:args.n_board]
    n_in = F.N_FRAMES * F.N_MFCC
    clip = [
        "/* Généré par phase3/gen_mfcc_data.py : NE PAS MODIFIER À LA MAIN. */",
        "#pragma once", "#include <stdint.h>", "",
        f"#define AUDIO_NUM_CLIPS   {len(sel)}",
        f"#define AUDIO_INPUT_LEN   {n_in}",
        f"#define AUDIO_NUM_CLASSES {len(classes)}",
        f'#define AUDIO_RUN_NAME    "{os.path.basename(os.path.normpath(args.run))}"', "",
        "static const char *const audio_class_names[AUDIO_NUM_CLASSES] = {"
        + ", ".join(f'"{c}"' for c in classes) + "};",
        c_array("audio_labels", labels[sel], "uint8_t", 20),
        "/* Audio brut int16, 1 s à 16 kHz par clip */",
        f"static const int16_t audio_clips[AUDIO_NUM_CLIPS][{F.CLIP_LEN}] = {{",
    ]
    for i in sel:
        clip.append("  {" + ",".join(str(int(v)) for v in audio[i]) + "},")
    clip += ["};", "/* Entrée int8 du modèle calculée sur PC (features.py + normalisation + quantification) */",
             f"static const int8_t audio_expected_input[AUDIO_NUM_CLIPS][AUDIO_INPUT_LEN] = {{"]
    for i in sel:
        clip.append("  {" + ",".join(str(int(v)) for v in ref_q[i].ravel()) + "},")
    clip += ["};", "/* Sortie int8 du modèle sur PC pour cette entrée */",
             f"static const int8_t audio_expected_output[AUDIO_NUM_CLIPS][AUDIO_NUM_CLASSES] = {{"]
    for i in sel:
        clip.append("  {" + ",".join(str(int(v)) for v in ref_out[i]) + "},")
    clip.append("};")
    open(os.path.join(args.fw, "generated", "audio_clips.h"), "w").write("\n".join(clip) + "\n")

    # ---------- host/clips_all.h (test sur PC : les 50 clips)
    host = ["/* Généré par phase3/gen_mfcc_data.py (test sur PC uniquement). */", "#pragma once", "#include <stdint.h>",
            f"#define HOST_NUM_CLIPS {len(audio)}",
            f"static const int16_t host_clips[HOST_NUM_CLIPS][{F.CLIP_LEN}] = {{"]
    host += ["  {" + ",".join(str(int(v)) for v in a) + "}," for a in audio]
    host += ["};", f"static const float host_expected_mfcc[HOST_NUM_CLIPS][{n_in}] = {{"]
    host += ["  {" + ",".join(c_float(v) for v in m.ravel()) + "}," for m in ref_f]
    host += ["};", f"static const int8_t host_expected_input[HOST_NUM_CLIPS][{n_in}] = {{"]
    host += ["  {" + ",".join(str(int(v)) for v in q.ravel()) + "}," for q in ref_q]
    host.append("};")
    os.makedirs(os.path.join(HERE, "host"), exist_ok=True)
    open(os.path.join(HERE, "host", "clips_all.h"), "w").write("\n".join(host) + "\n")

    print(f"tables   : {len(weights)} poids mel (au lieu de {F.N_BINS * F.N_MEL}), cases FFT utiles 0..{int((start + length).max()) - 1}")
    print(f"clips    : {len(sel)} pour la carte ({len(sel) * F.CLIP_LEN * 2 // 1024} Ko de flash), "
          f"classes {[classes[l] for l in labels[sel]]}")
    print(f"référence PC sur les {len(audio)} clips : {acc * 100:.0f} % de bonnes réponses")
    print(f"-> {os.path.normpath(os.path.join(args.fw, 'generated'))}/mfcc_tables.h, audio_clips.h ; host/clips_all.h")


if __name__ == "__main__":
    main()
