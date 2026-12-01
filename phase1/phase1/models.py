"""
PHASE 1 — Architectures candidates. Toutes ont la même entrée (49 x 10 x 1 MFCC normalisés)
et la même sortie (12 probabilités), pour que seul le réseau change d'un essai à l'autre.

| nom         | idée testée                                                         |
|-------------|---------------------------------------------------------------------|
| baseline    | référence actuelle : 2 conv 3x3 (8, 16 canaux) + max-pooling          |
| baseline_s2 | même réseau, première conv avec un pas de 2 (moins de sorties)        |
| cnn_large   | CNN plus large, canaux multiples de 8, global average pooling         |
| tcnn        | conv temporelle : les 10 MFCC deviennent 10 canaux (supprime le canal unique) |
| tcnn_ap     | tcnn, moyenne finale en AVERAGE_POOL_2D (CMSIS-NN) au lieu de MEAN    |
| dscnn_xs    | DS-CNN réduit : conv d'entrée pas de 2 + 3 blocs depthwise/pointwise, 32 canaux |
| dscnn_s     | DS-CNN "small" de référence (MLPerf Tiny) : 64 canaux, 4 blocs        |
| tcnn_v_...  | variantes de tcnn_ap (phase 2), nom = paramètres, voir tcnn_v()       |

BatchNormalization est fusionnée dans les convolutions par le convertisseur TFLite,
Dropout disparaît à l'inférence : ni l'une ni l'autre ne coûte sur la carte.
"""
import tensorflow as tf
from tensorflow.keras import layers as L

INPUT_SHAPE = (49, 10, 1)
BN_MOMENTUM = 0.9   # 0.99 (défaut Keras) : statistiques trop lentes à converger, le DS-CNN restait
                    # au hasard en validation sur un petit jeu de test. 0.9 : même règle pour tous.


def _conv_bn(x, filters, kernel, strides=1):
    x = L.Conv2D(filters, kernel, strides=strides, padding="same", use_bias=False)(x)
    x = L.BatchNormalization(momentum=BN_MOMENTUM)(x)
    return L.ReLU()(x)


def _ds_block(x, filters):
    x = L.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
    x = L.BatchNormalization(momentum=BN_MOMENTUM)(x)
    x = L.ReLU()(x)
    return _conv_bn(x, filters, 1)


def baseline(n):
    i = L.Input(INPUT_SHAPE)
    x = L.Conv2D(8, 3, padding="same", activation="relu")(i)
    x = L.MaxPooling2D(2)(x)
    x = L.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = L.MaxPooling2D(2)(x)
    x = L.Flatten()(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name="baseline")


def baseline_s2(n):
    i = L.Input(INPUT_SHAPE)
    x = L.Conv2D(8, 3, strides=2, padding="same", activation="relu")(i)   # 25 x 5 x 8
    x = L.Conv2D(16, 3, padding="same", activation="relu")(x)             # 25 x 5 x 16
    x = L.MaxPooling2D(2)(x)                                             # 12 x 2 x 16
    x = L.Flatten()(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name="baseline_s2")


def cnn_large(n):
    i = L.Input(INPUT_SHAPE)
    x = _conv_bn(i, 16, 3, strides=2)        # 25 x 5 x 16
    x = _conv_bn(x, 32, 3)                   # 25 x 5 x 32
    x = L.MaxPooling2D(2)(x)                 # 12 x 2 x 32
    x = _conv_bn(x, 32, 3)                   # 12 x 2 x 32
    x = L.GlobalAveragePooling2D()(x)        # 32
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name="cnn_large")


def tcnn(n):
    i = L.Input(INPUT_SHAPE)
    x = L.Reshape((49, 1, 10))(i)            # 49 instants, 10 canaux
    x = _conv_bn(x, 32, (3, 1), strides=(2, 1))   # 25 x 1 x 32
    x = _conv_bn(x, 32, (3, 1))                    # 25 x 1 x 32
    x = _conv_bn(x, 48, (3, 1), strides=(2, 1))   # 13 x 1 x 48
    x = _conv_bn(x, 48, (3, 1))                    # 13 x 1 x 48
    x = L.GlobalAveragePooling2D()(x)              # 48
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name="tcnn")


def tcnn_ap(n):
    """Même réseau que tcnn, même fonction calculée. Seule l'écriture de la moyenne finale change :
    GlobalAveragePooling2D devient MEAN dans le .tflite (noyau générique de TFLite Micro),
    AveragePooling2D sur toute la durée devient AVERAGE_POOL_2D (noyau CMSIS-NN).
    Les poids de tcnn se recopient tels quels : voir make_tcnn_ap.py."""
    i = L.Input(INPUT_SHAPE)
    x = L.Reshape((49, 1, 10))(i)
    x = _conv_bn(x, 32, (3, 1), strides=(2, 1))
    x = _conv_bn(x, 32, (3, 1))
    x = _conv_bn(x, 48, (3, 1), strides=(2, 1))
    x = _conv_bn(x, 48, (3, 1))                    # 13 x 1 x 48
    x = L.AveragePooling2D(pool_size=(x.shape[1], x.shape[2]))(x)   # 1 x 1 x 48
    x = L.Flatten()(x)                             # 48
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name="tcnn_ap")


def dscnn_xs(n):
    i = L.Input(INPUT_SHAPE)
    x = _conv_bn(i, 32, (10, 4), strides=2)  # 25 x 5 x 32
    for _ in range(3):
        x = _ds_block(x, 32)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name="dscnn_xs")


def dscnn_s(n):
    i = L.Input(INPUT_SHAPE)
    x = L.Dropout(0.2)(i)
    x = _conv_bn(x, 64, (10, 4), strides=2)  # 25 x 5 x 64
    for _ in range(4):
        x = _ds_block(x, 64)
    x = L.Dropout(0.4)(x)
    x = L.GlobalAveragePooling2D()(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name="dscnn_s")


def tcnn_v(n, w1=32, w2=48, depth=2, k=3, stages=2):
    """Famille tcnn_ap paramétrée (exploration de la phase 2).
    stages étages ; chacun commence par une conv temporelle à pas de 2, suivie de depth-1 conv.
    Largeurs : w1 pour le premier étage, w2 pour les suivants. Noyau k x 1.
    tcnn_v(n, 32, 48, 2, 3, 2) est exactement tcnn_ap."""
    i = L.Input(INPUT_SHAPE)
    x = L.Reshape((49, 1, 10))(i)
    for s in range(stages):
        w = w1 if s == 0 else w2
        x = _conv_bn(x, w, (k, 1), strides=(2, 1))
        for _ in range(depth - 1):
            x = _conv_bn(x, w, (k, 1))
    x = L.AveragePooling2D(pool_size=(x.shape[1], x.shape[2]))(x)
    x = L.Flatten()(x)
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(i, L.Dense(n, activation="softmax")(x), name=tcnn_v_name(w1, w2, depth, k, stages))


def tcnn_v_name(w1, w2, depth, k, stages):
    return f"tcnn_v_{w1}_{w2}_d{depth}_k{k}_s{stages}"


def _parse_tcnn_v(name):
    """'tcnn_v_32_48_d2_k3_s2' -> dict des paramètres de tcnn_v."""
    p = name.split("_")[2:]
    return {"w1": int(p[0]), "w2": int(p[1]), "depth": int(p[2][1:]), "k": int(p[3][1:]), "stages": int(p[4][1:])}


ARCHITECTURES = {f.__name__: f for f in (baseline, baseline_s2, cnn_large, tcnn, tcnn_ap, dscnn_xs, dscnn_s)}


def build(name, n_classes):
    if name.startswith("tcnn_v_"):
        return tcnn_v(n_classes, **_parse_tcnn_v(name))
    if name not in ARCHITECTURES:
        raise ValueError(f"architecture inconnue '{name}'. Choix : {', '.join(ARCHITECTURES)}, ou tcnn_v_<w1>_<w2>_d<depth>_k<k>_s<stages>")
    return ARCHITECTURES[name](n_classes)
