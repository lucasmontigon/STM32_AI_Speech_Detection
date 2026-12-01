// Généré par export_to_c.py — ne pas modifier à la main
#pragma once
#include <stdint.h>

#define KWS_NUM_LAYERS 8

// Opération TFLite et nombre de multiplications-additions (MACs), dans l'ordre d'exécution
static const char* const kws_layer_ops[KWS_NUM_LAYERS] = {
  "RESHAPE",
  "CONV_2D",
  "CONV_2D",
  "CONV_2D",
  "CONV_2D",
  "AVERAGE_POOL_2D",
  "FULLY_CONNECTED",
  "SOFTMAX",
};

static const char* const kws_layer_desc[KWS_NUM_LAYERS] = {
  "49x1x10",
  "5x1, 10->32 ch",
  "5x1, 32->32 ch",
  "5x1, 32->48 ch",
  "5x1, 48->48 ch",
  "1x1x48",
  "48->12",
  "12",
};

static const uint32_t kws_layer_macs[KWS_NUM_LAYERS] = {
  0,
  40000,
  128000,
  99840,
  149760,
  0,
  576,
  0,
};
