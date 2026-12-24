// XQ-IDS speed-optimized kernels (same integer maths as xqids_core.h, compiled with -O2)
#pragma once
#include "xqids_core.h"
#pragma GCC push_options
#pragma GCC optimize ("O2")

// int8 weights; the input already has its zero point removed (int16)
static void xq_dense8_fast(const int16_t* x, int nin, const int8_t* W, const int32_t* B,
                           const int32_t* QM, const int32_t* SH, int nout, int32_t zo, int8_t* out) {
  for (int o = 0; o < nout; o++) {
    const int8_t* w = W + o * nin;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0; int j = 0;
    for (; j + 3 < nin; j += 4) { a0 += x[j] * w[j]; a1 += x[j+1] * w[j+1]; a2 += x[j+2] * w[j+2]; a3 += x[j+3] * w[j+3]; }
    for (; j < nin; j++) a0 += x[j] * w[j];
    int32_t v = xq_requant(B[o] + a0 + a1 + a2 + a3, QM[o], SH[o]) + zo;
    out[o] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
  }
}
// same, with the weights widened to int16 (kept in RAM)
static void xq_dense16_fast(const int16_t* x, int nin, const int16_t* W, const int32_t* B,
                            const int32_t* QM, const int32_t* SH, int nout, int32_t zo, int8_t* out) {
  for (int o = 0; o < nout; o++) {
    const int16_t* w = W + o * nin;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0; int j = 0;
    for (; j + 3 < nin; j += 4) { a0 += x[j] * w[j]; a1 += x[j+1] * w[j+1]; a2 += x[j+2] * w[j+2]; a3 += x[j+3] * w[j+3]; }
    for (; j < nin; j++) a0 += x[j] * w[j];
    int32_t v = xq_requant(B[o] + a0 + a1 + a2 + a3, QM[o], SH[o]) + zo;
    out[o] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
  }
}
static inline void xq_offset(const int8_t* q, int n, int32_t zi, int16_t* x) { for (int j = 0; j < n; j++) x[j] = (int16_t)(q[j] - zi); }

// weights passed in, so the same code serves flash or RAM copies
typedef struct { const int8_t *W1, *W2, *W3; const int32_t *B1, *B2, *B3, *QM1, *QM2, *QM3, *SH1, *SH2, *SH3; } xq_i8w;
typedef struct { const int16_t *W1, *W2, *W3; const int32_t *B1, *B2, *B3, *QM1, *QM2, *QM3, *SH1, *SH2, *SH3; } xq_i16w;
typedef struct { const float *W1, *W2, *W3, *B1, *B2, *B3; } xq_f32w;

static int xq_argmax8(const int8_t* lg) { int b = 0; for (int k = 1; k < 8; k++) if (lg[k] > lg[b]) b = k; return b; }

static int xq_predict_int8_fast(const int8_t* q, const xq_i8w* m, int8_t* lg) {
  int16_t x0[XQ_N_FEAT], x1[XQ_H1], x2[XQ_H2]; int8_t h1[XQ_H1], h2[XQ_H2];
  xq_offset(q, XQ_N_FEAT, XQ_ZI1, x0);  xq_dense8_fast(x0, XQ_N_FEAT, m->W1, m->B1, m->QM1, m->SH1, XQ_H1, XQ_ZO1, h1);
  xq_offset(h1, XQ_H1, XQ_ZI2, x1); xq_dense8_fast(x1, XQ_H1, m->W2, m->B2, m->QM2, m->SH2, XQ_H2, XQ_ZO2, h2);
  xq_offset(h2, XQ_H2, XQ_ZI3, x2);  xq_dense8_fast(x2, XQ_H2, m->W3, m->B3, m->QM3, m->SH3, 8, XQ_ZO3, lg);
  return xq_argmax8(lg);
}
static int xq_predict_int16w_fast(const int8_t* q, const xq_i16w* m, int8_t* lg) {
  int16_t x0[XQ_N_FEAT], x1[XQ_H1], x2[XQ_H2]; int8_t h1[XQ_H1], h2[XQ_H2];
  xq_offset(q, XQ_N_FEAT, XQ_ZI1, x0);  xq_dense16_fast(x0, XQ_N_FEAT, m->W1, m->B1, m->QM1, m->SH1, XQ_H1, XQ_ZO1, h1);
  xq_offset(h1, XQ_H1, XQ_ZI2, x1); xq_dense16_fast(x1, XQ_H1, m->W2, m->B2, m->QM2, m->SH2, XQ_H2, XQ_ZO2, h2);
  xq_offset(h2, XQ_H2, XQ_ZI3, x2);  xq_dense16_fast(x2, XQ_H2, m->W3, m->B3, m->QM3, m->SH3, 8, XQ_ZO3, lg);
  return xq_argmax8(lg);
}
static void xq_dense_f32_fast(const float* in, int nin, const float* W, const float* B, int nout, int relu, float* out) {
  for (int o = 0; o < nout; o++) {
    const float* w = W + o * nin; float acc = B[o];
    for (int j = 0; j < nin; j++) acc += in[j] * w[j];
    out[o] = (relu && acc < 0.0f) ? 0.0f : acc;
  }
}
static int xq_predict_fp32_fast(const float* z, const xq_f32w* m) {
  float h1[XQ_H1], h2[XQ_H2], lg[8];
  xq_dense_f32_fast(z, XQ_N_FEAT, m->W1, m->B1, XQ_H1, 1, h1);
  xq_dense_f32_fast(h1, XQ_H1, m->W2, m->B2, XQ_H2, 1, h2);
  xq_dense_f32_fast(h2, XQ_H2, m->W3, m->B3, 8, 0, lg);
  int b = 0; for (int k = 1; k < 8; k++) if (lg[k] > lg[b]) b = k; return b;
}
#pragma GCC pop_options
