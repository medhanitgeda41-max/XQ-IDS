// XQ-IDS core: preprocessing, INT8 and FP32 inference (plain C, no libraries)
#pragma once
#include <stdint.h>
#include <math.h>
#include "xqids_model.h"

// raw CICIoT2023 features -> sign(x)*log1p(|x|) -> standardize (same as Colab)
static inline void xq_preprocess(const float* raw, float* z) {
  for (int j = 0; j < XQ_N_FEAT; j++) {
    float t = log1pf(fabsf(raw[j]));
    if (raw[j] < 0.0f) t = -t;
    z[j] = (t - XQ_MEAN[j]) / XQ_SCALE[j];
  }
}

// float -> int8 input (TFLite Quantize: round half away from zero)
static inline void xq_quantize(const float* z, int8_t* q) {
  for (int j = 0; j < XQ_N_FEAT; j++) {
    int32_t v = (int32_t)roundf(z[j] / XQ_IN_SCALE) + XQ_IN_ZP;
    q[j] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
  }
}

// TFLite reference requantization (single rounding)
static inline int32_t xq_requant(int32_t acc, int32_t qm, int32_t sh) {
  int32_t ts = 31 - sh;
  int64_t r = (int64_t)acc * (int64_t)qm + ((int64_t)1 << (ts - 1));
  return (int32_t)(r >> ts);
}

static void xq_dense_i8(const int8_t* in, int nin, const int8_t* W, const int32_t* B,
                        const int32_t* QM, const int32_t* SH, int nout,
                        int32_t zi, int32_t zo, int8_t* out) {
  for (int o = 0; o < nout; o++) {
    int32_t acc = B[o];
    const int8_t* w = W + o * nin;
    for (int j = 0; j < nin; j++) acc += ((int32_t)in[j] - zi) * (int32_t)w[j];
    int32_t v = xq_requant(acc, QM[o], SH[o]) + zo;
    out[o] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));   // ReLU is the clamp at zo=-128
  }
}

// INT8 MLP N-H1-H2-8; returns the class with the largest logit
static int xq_predict_int8(const int8_t* q, int8_t* logits) {
  int8_t h1[XQ_H1], h2[XQ_H2];
  xq_dense_i8(q, XQ_N_FEAT, XQ_W1, XQ_B1, XQ_QM1, XQ_SH1, XQ_H1, XQ_ZI1, XQ_ZO1, h1);
  xq_dense_i8(h1, XQ_H1, XQ_W2, XQ_B2, XQ_QM2, XQ_SH2, XQ_H2, XQ_ZI2, XQ_ZO2, h2);
  xq_dense_i8(h2, XQ_H2, XQ_W3, XQ_B3, XQ_QM3, XQ_SH3, 8, XQ_ZI3, XQ_ZO3, logits);
  int best = 0;
  for (int k = 1; k < 8; k++) if (logits[k] > logits[best]) best = k;
  return best;
}

static void xq_dense_f32(const float* in, int nin, const float* W, const float* B,
                         int nout, int relu, float* out) {
  for (int o = 0; o < nout; o++) {
    float acc = B[o];
    const float* w = W + o * nin;
    for (int j = 0; j < nin; j++) acc += in[j] * w[j];
    out[o] = (relu && acc < 0.0f) ? 0.0f : acc;
  }
}

static int xq_predict_fp32(const float* z) {
  float h1[XQ_H1], h2[XQ_H2], lg[8];
  xq_dense_f32(z, XQ_N_FEAT, XQ_FW1, XQ_FB1, XQ_H1, 1, h1);
  xq_dense_f32(h1, XQ_H1, XQ_FW2, XQ_FB2, XQ_H2, 1, h2);
  xq_dense_f32(h2, XQ_H2, XQ_FW3, XQ_FB3, 8, 0, lg);
  int best = 0;
  for (int k = 1; k < 8; k++) if (lg[k] > lg[best]) best = k;
  return best;
}
