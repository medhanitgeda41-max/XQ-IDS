// XQ-IDS on-device KernelSHAP (plain C, no libraries)
// Follows the KernelExplainer of the Python shap library, as used in Colab and on the Raspberry Pi:
//  - the explained output is the probability of one class (INT8: the dequantized INT8 softmax output);
//  - features whose value equals every background value get SHAP 0 and are left out;
//  - coalition sizes are weighted by the Shapley kernel (M-1)/(s(M-s)); a size whose subsets all fit in
//    the budget is enumerated (with its complement), the rest of the budget is drawn at random in
//    complementary pairs, and duplicate draws add up their weight;
//  - SHAP values come from weighted least squares with the constraint sum(phi) = f(x) - E[f],
//    by eliminating the last varying feature (shap's own method).
// The same seed gives INT8 and FP32 the same coalitions, as in the XQ-IDS gate.
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "xqids_core.h"
#include "xqids_shap_bg.h"   // XQ_N_BG, XQ_BG_RAW[XQ_N_BG * XQ_N_FEAT], XQ_LOGIT_SCALE, XQ_PROB_SCALE, XQ_PROB_ZP

#ifndef XQ_SHAP_NS
#define XQ_SHAP_NS 400          // coalitions (nsamples), as in Colab
#endif
#define XQ_SHAP_MAXM 64         // up to 64 features (one bit each)

typedef void (*xq_logit_fn)(const float* z, float* lg);   // dequantized logits of one record
typedef struct { xq_logit_fn logits; int int8_out; } xq_model_fn;

static float XQ_BGZ[XQ_N_BG * XQ_N_FEAT];               // background after preprocessing
static void xq_shap_init(void) {
  for (int b = 0; b < XQ_N_BG; b++) xq_preprocess(&XQ_BG_RAW[b * XQ_N_FEAT], &XQ_BGZ[b * XQ_N_FEAT]);
}

// probability of class c; for the INT8 model rounded to the INT8 output grid, as the TFLite model returns it
static float xq_prob(const xq_model_fn* m, const float* z, int c) {
  float lg[8], mx, s = 0.0f, p;
  m->logits(z, lg);
  mx = lg[0];
  for (int k = 1; k < 8; k++) if (lg[k] > mx) mx = lg[k];
  for (int k = 0; k < 8; k++) s += expf(lg[k] - mx);
  p = expf(lg[c] - mx) / s;
  if (m->int8_out) {
    int32_t q = (int32_t)roundf(p / XQ_PROB_SCALE) + XQ_PROB_ZP;
    q = q < -128 ? -128 : (q > 127 ? 127 : q);
    p = (float)(q - XQ_PROB_ZP) * XQ_PROB_SCALE;
  }
  return p;
}

// small xorshift generator (same seed -> same coalitions)
static uint32_t xq_rs;
static inline uint32_t xq_rand(void) { xq_rs ^= xq_rs << 13; xq_rs ^= xq_rs >> 17; xq_rs ^= xq_rs << 5; return xq_rs; }
static inline float xq_unif(void) { return (xq_rand() >> 8) * (1.0f / 16777216.0f); }

static double xq_binom(int n, int k) { double r = 1; for (int i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }

// v(S): mean over the background of f(x with the features in S, background elsewhere)
static float xq_value(const xq_model_fn* m, const float* x, const int* var, int M, uint64_t mask, int c) {
  float z[XQ_N_FEAT]; double acc = 0;
  for (int b = 0; b < XQ_N_BG; b++) {
    const float* bg = &XQ_BGZ[b * XQ_N_FEAT];
    memcpy(z, bg, sizeof(z));
    for (int k = 0; k < M; k++) if (mask >> k & 1) z[var[k]] = x[var[k]];
    acc += xq_prob(m, z, c);
  }
  return (float)(acc / XQ_N_BG);
}

// Coalitions are built once per record (they depend only on M and the seed) and reused for both models.
typedef struct { uint64_t mask[XQ_SHAP_NS]; double w[XQ_SHAP_NS]; int n; } xq_coal;

static int xq_find(const xq_coal* C, uint64_t m) { for (int i = 0; i < C->n; i++) if (C->mask[i] == m) return i; return -1; }

static void xq_build_coalitions(int M, uint32_t seed, xq_coal* C) {
  int nss = (M - 1 + 1) / 2, npaired = (M - 1) / 2;                 // ceil((M-1)/2), floor((M-1)/2)
  double wv[XQ_SHAP_MAXM], rw[XQ_SHAP_MAXM], tot = 0;
  int ns = XQ_SHAP_NS; double maxs = ldexp(1.0, M) - 2; if (ns > maxs) ns = (int)maxs;
  for (int s = 1; s <= nss; s++) { wv[s] = (M - 1.0) / (s * (double)(M - s)); if (s <= npaired) wv[s] *= 2; tot += wv[s]; }
  for (int s = 1; s <= nss; s++) { wv[s] /= tot; rw[s] = wv[s]; }
  C->n = 0; int left = ns, nfull = 0;
  for (int s = 1; s <= nss; s++) {
    double nsub = xq_binom(M, s) * (s <= npaired ? 2 : 1);
    if (left * rw[s] / nsub >= 1.0 - 1e-8 && s == 1) {               // only size 1 can be enumerated within 400 samples
      nfull++; left -= (int)nsub;
      if (rw[s] < 1.0) for (int t = s + 1; t <= nss; t++) rw[t] /= (1.0 - rw[s]);
      double w = wv[s] / xq_binom(M, s); if (s <= npaired) w /= 2.0;
      uint64_t all = (M == 64) ? ~0ULL : ((1ULL << M) - 1);
      for (int k = 0; k < M; k++) {
        C->mask[C->n] = 1ULL << k; C->w[C->n++] = w;
        if (s <= npaired) { C->mask[C->n] = all ^ (1ULL << k); C->w[C->n++] = w; }
      }
    } else break;
  }
  int nfixed = C->n; double wleft = 0;
  for (int s = 1; s <= nss; s++) wleft += wv[s];
  for (int s = 1; s <= nfull; s++) wleft -= wv[s];
  if (left > 0 && nfull < nss) {
    for (int s = nfull + 1; s <= npaired; s++) rw[s] /= 2.0;           // a paired draw gives two samples (as in shap)
    double rsum = 0; for (int s = nfull + 1; s <= nss; s++) rsum += rw[s];
    xq_rs = seed ? seed : 1u;
    int tries = 0;
    while (left > 0 && tries < 4 * XQ_SHAP_NS) {
      tries++;
      double u = xq_unif() * rsum; int s = nfull + 1;
      while (s < nss && u > rw[s]) { u -= rw[s]; s++; }
      uint64_t m = 0; int got = 0;                                    // random subset of size s
      while (got < s) { int k = xq_rand() % M; if (!(m >> k & 1)) { m |= 1ULL << k; got++; } }
      int i = xq_find(C, m);
      if (i >= nfixed) C->w[i] += 1.0; else if (i < 0) { C->mask[C->n] = m; C->w[C->n++] = 1.0; left--; }
      if (left > 0 && s <= npaired) {
        uint64_t all = (M == 64) ? ~0ULL : ((1ULL << M) - 1), mc = all ^ m;
        i = xq_find(C, mc);
        if (i >= nfixed) C->w[i] += 1.0; else if (i < 0) { C->mask[C->n] = mc; C->w[C->n++] = 1.0; left--; }
      }
    }
    double ws = 0; for (int i = nfixed; i < C->n; i++) ws += C->w[i];
    for (int i = nfixed; i < C->n; i++) C->w[i] *= wleft / ws;
  }
}

// solve A w = b (n x n, row-major, A is overwritten); Gaussian elimination with partial pivoting
static void xq_solve(double* A, double* b, int n) {
  for (int i = 0; i < n; i++) {
    int p = i; for (int r = i + 1; r < n; r++) if (fabs(A[r * n + i]) > fabs(A[p * n + i])) p = r;
    if (p != i) { for (int k = 0; k < n; k++) { double t = A[i * n + k]; A[i * n + k] = A[p * n + k]; A[p * n + k] = t; } double t = b[i]; b[i] = b[p]; b[p] = t; }
    double d = A[i * n + i]; if (fabs(d) < 1e-12) d = (d < 0 ? -1e-12 : 1e-12);
    for (int r = i + 1; r < n; r++) {
      double f = A[r * n + i] / d; if (f == 0) continue;
      for (int k = i; k < n; k++) A[r * n + k] -= f * A[i * n + k];
      b[r] -= f * b[i];
    }
  }
  for (int i = n - 1; i >= 0; i--) {
    double s = b[i]; for (int k = i + 1; k < n; k++) s -= A[i * n + k] * b[k];
    double d = A[i * n + i]; if (fabs(d) < 1e-12) d = (d < 0 ? -1e-12 : 1e-12);
    b[i] = s / d;
  }
}

// varying features of record x (others get SHAP 0); returns M
static int xq_varying(const float* x, int* var) {
  int M = 0;
  for (int j = 0; j < XQ_N_FEAT; j++) {
    int v = 0;
    for (int b = 0; b < XQ_N_BG && !v; b++) v = XQ_BGZ[b * XQ_N_FEAT + j] != x[j];
    if (v) var[M++] = j;
  }
  return M;
}

static double XQ_A[(XQ_N_FEAT - 1) * (XQ_N_FEAT - 1)];
static double XQ_bb[XQ_SHAP_MAXM];

// SHAP values of class c for record x (preprocessed); phi[XQ_N_FEAT]. Uses coalitions C over the varying features var[0..M-1].
static void xq_kernel_shap(const xq_model_fn* m, const float* x, int c, const int* var, int M, const xq_coal* C,
                           float* phi, void (*tick)(void)) {
  for (int j = 0; j < XQ_N_FEAT; j++) phi[j] = 0.0f;
  float fnull = xq_value(m, x, var, M, 0ULL, c);
  float fx = xq_prob(m, x, c);
  if (M == 0) return;
  if (M == 1) { phi[var[0]] = fx - fnull; return; }
  int n = M - 1; double delta = fx - fnull;
  memset(XQ_A, 0, sizeof(double) * n * n); memset(XQ_bb, 0, sizeof(double) * n);
  double a[XQ_SHAP_MAXM];
  for (int i = 0; i < C->n; i++) {
    uint64_t mk = C->mask[i];
    double y = xq_value(m, x, var, M, mk, c) - fnull;
    double zl = (mk >> (M - 1)) & 1;
    double t = y - zl * delta;
    for (int k = 0; k < n; k++) a[k] = (double)((mk >> k) & 1) - zl;
    double w = C->w[i];
    for (int r = 0; r < n; r++) { if (a[r] == 0) continue; double wr = w * a[r]; XQ_bb[r] += wr * t; for (int k = 0; k < n; k++) XQ_A[r * n + k] += wr * a[k]; }
    if (tick && (i & 7) == 0) tick();
  }
  xq_solve(XQ_A, XQ_bb, n);
  double s = 0;
  for (int k = 0; k < n; k++) { phi[var[k]] = (float)XQ_bb[k]; s += XQ_bb[k]; }
  phi[var[n]] = (float)(delta - s);
}

// ---- comparison of two explanations, the XQ-IDS gate (on |phi|) ----
static void xq_rank(const float* v, int n, float* rank) {           // average ranks, ties shared
  int idx[XQ_N_FEAT];
  for (int i = 0; i < n; i++) idx[i] = i;
  for (int i = 1; i < n; i++) { int t = idx[i], j = i - 1; while (j >= 0 && v[idx[j]] > v[t]) { idx[j + 1] = idx[j]; j--; } idx[j + 1] = t; }
  for (int i = 0; i < n;) { int j = i; while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) j++; float r = 0.5f * (i + j) + 1; for (int k = i; k <= j; k++) rank[idx[k]] = r; i = j + 1; }
}
static float xq_spearman(const float* a, const float* b, int n) {
  float ra[XQ_N_FEAT], rb[XQ_N_FEAT]; double ma = 0, mb = 0, sab = 0, saa = 0, sbb = 0;
  xq_rank(a, n, ra); xq_rank(b, n, rb);
  for (int i = 0; i < n; i++) { ma += ra[i]; mb += rb[i]; } ma /= n; mb /= n;
  for (int i = 0; i < n; i++) { sab += (ra[i] - ma) * (rb[i] - mb); saa += (ra[i] - ma) * (ra[i] - ma); sbb += (rb[i] - mb) * (rb[i] - mb); }
  return (saa > 0 && sbb > 0) ? (float)(sab / sqrt(saa * sbb)) : 0.0f;
}
static void xq_topk(const float* v, int n, int k, int* out) {        // indices of the k largest values (stable)
  int used[XQ_N_FEAT] = {0};
  for (int t = 0; t < k; t++) { int b = -1; for (int i = 0; i < n; i++) if (!used[i] && (b < 0 || v[i] > v[b])) b = i; used[b] = 1; out[t] = b; }
}
static float xq_overlap10(const float* a, const float* b, int n) {
  int ta[10], tb[10], c = 0; xq_topk(a, n, 10, ta); xq_topk(b, n, 10, tb);
  for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) c += ta[i] == tb[j];
  return c / 10.0f;
}
