// XQ-IDS on ESP32 (v4): INT8 intrusion detection with verified explanations, now computed on the device
// Times 5 set-ups on 5,000 CICIoT2023 test records stored in flash:
//   1 INT8 reference code, weights in flash
//   2 INT8 speed-optimized, int8 weights in RAM
//   3 INT8 speed-optimized, weights widened to int16 in RAM
//   4 FP32 reference code, weights in flash
//   5 FP32 speed-optimized, weights in RAM
// Board: ESP32 Dev Module. Tools -> Partition Scheme -> "Huge APP (3MB No OTA/1MB SPIFFS)".
// The full run takes about 30 minutes (2 for the speed test, about 27 for the on-device SHAP check of 40 records):
// keep the Serial Monitor open and wait for "Done".
#include <string.h>
#include <stdlib.h>
#include "xqids_core.h"
#include "xqids_fast.h"
#include "xqids_testdata.h"
#define XQ_SHAP_PER_CLASS 5     // records explained on the device per predicted class (5 x 8 = 40 records)
#include "xqids_shap.h"
#include "esp_timer.h"

// Large buffers are taken from the heap in setup(): static arrays this big do not fit the ESP32's static RAM area.
static uint8_t* pred[5];
static int8_t  *rW1, *rW2, *rW3;
static int16_t *sW1, *sW2, *sW3;
static int32_t rB1[XQ_H1], rB2[XQ_H2], rB3[8], rQM1[XQ_H1], rQM2[XQ_H2], rQM3[8], rSH1[XQ_H1], rSH2[XQ_H2], rSH3[8];
static float   *rFW1, *rFW2, *rFW3, rFB1[XQ_H1], rFB2[XQ_H2], rFB3[8];
static void* take(size_t bytes) {
  void* p = malloc(bytes);
  if (!p) { Serial.printf("Out of memory (%u bytes)\n", (unsigned)bytes); while (true) delay(1000); }
  return p;
}
static xq_i8w  M8;  static xq_i16w M16;  static xq_f32w MF;
static int have16 = 1;   // 0 if the int16 copy of the weights does not fit in RAM (large networks)
static void* try_take(size_t bytes) { return malloc(bytes); }

static void metrics(const char* name, const uint8_t* p) {
  int cm[8][8] = {{0}};
  for (int i = 0; i < XQ_N_TEST; i++) cm[XQ_TEST_Y[i]][p[i]]++;
  int correct = 0; float f1sum = 0;
  for (int k = 0; k < 8; k++) correct += cm[k][k];
  Serial.printf("\n--- %s confusion matrix (rows = true, cols = predicted) ---\n", name);
  for (int k = 0; k < 8; k++) {
    int tp = cm[k][k], fp = 0, fn = 0;
    for (int j = 0; j < 8; j++) { if (j != k) { fp += cm[j][k]; fn += cm[k][j]; } }
    f1sum += (2.0f * tp + fp + fn) > 0 ? 2.0f * tp / (2.0f * tp + fp + fn) : 0.0f;
    Serial.printf("%-10s", XQ_LABELS[k]);
    for (int j = 0; j < 8; j++) Serial.printf("%6d", cm[k][j]);
    Serial.println();
  }
  Serial.printf("%s accuracy: %.4f   macro-F1: %.4f\n", name, (float)correct / XQ_N_TEST, f1sum / 8.0f);
}

static double timed_pass(int mode, int n, double* pre_us) {
  float z[XQ_N_FEAT]; int8_t q[XQ_N_FEAT]; int8_t lg[8];
  int64_t t_pre = 0, t_inf = 0;
  for (int i = 0; i < n; i++) {
    int64_t a = esp_timer_get_time();
    xq_preprocess(&XQ_TEST_X[i * XQ_N_FEAT], z);
    xq_quantize(z, q);
    int64_t b = esp_timer_get_time();
    int c;
    switch (mode) {
      case 0: c = xq_predict_int8(q, lg); break;
      case 1: c = xq_predict_int8_fast(q, &M8, lg); break;
      case 2: c = xq_predict_int16w_fast(q, &M16, lg); break;
      case 3: c = xq_predict_fp32(z); break;
      default: c = xq_predict_fp32_fast(z, &MF); break;
    }
    int64_t d = esp_timer_get_time();
    pred[mode][i] = (uint8_t)c;
    t_pre += b - a; t_inf += d - b;
    if ((i & 255) == 0) delay(1);  // let background tasks run (outside timed parts)
  }
  if (pre_us) *pre_us = (double)t_pre / n;
  return (double)t_inf / n;
}

// ---------- On-device SHAP check: XQ_SHAP_PER_CLASS records per predicted class ----------
// Logits of the fast set-ups (same results as the reference code, about twice as fast)
static void lg_int8_fast(const float* z, float* lg) {
  int8_t q[XQ_N_FEAT], l[8]; xq_quantize(z, q);
  if (have16) xq_predict_int16w_fast(q, &M16, l); else xq_predict_int8_fast(q, &M8, l);
  for (int k = 0; k < 8; k++) lg[k] = (l[k] - XQ_ZO3) * XQ_LOGIT_SCALE;
}
static void lg_fp32_fast(const float* z, float* lg) {
  float h1[XQ_H1], h2[XQ_H2];
  xq_dense_f32_fast(z, XQ_N_FEAT, MF.W1, MF.B1, XQ_H1, 1, h1);
  xq_dense_f32_fast(h1, XQ_H1, MF.W2, MF.B2, XQ_H2, 1, h2);
  xq_dense_f32_fast(h2, XQ_H2, MF.W3, MF.B3, 8, 0, lg);
}
static void shap_tick(void) { delay(1); }
static xq_coal SC;

static void print_top(const char* tag, const float* a) {
  int t[5]; xq_topk(a, XQ_N_FEAT, 5, t);
  Serial.printf("    %s top-5: %s, %s, %s, %s, %s\n", tag, XQ_FEAT_NAMES[t[0]], XQ_FEAT_NAMES[t[1]], XQ_FEAT_NAMES[t[2]],
                XQ_FEAT_NAMES[t[3]], XQ_FEAT_NAMES[t[4]]);
}

static void shap_check(void) {
  Serial.printf("\n--- On-device SHAP check: KernelSHAP with %d background records and %d coalitions ---\n", XQ_N_BG, XQ_SHAP_NS);
  Serial.printf("%d records per class predicted by INT8: the ESP32 explains each with INT8 and with FP32 (same coalitions)\n", XQ_SHAP_PER_CLASS);
  Serial.println("and checks top-10 overlap >= 0.8 and Spearman rho >= 0.9 on |SHAP| (the XQ-IDS gate). About 15-40 s per record.");
  xq_shap_init();
  xq_model_fn MI = {lg_int8_fast, 1}, MFn = {lg_fp32_fast, 0};
  float z[XQ_N_FEAT], pi[XQ_N_FEAT], pf[XQ_N_FEAT], ai[XQ_N_FEAT], af[XQ_N_FEAT]; int var[XQ_N_FEAT];
  int done = 0, passed = 0, sum_sg = 0; double sum_t8 = 0, sum_t32 = 0, sum_rho = 0;
  int cls_done[8] = {0}, cls_pass[8] = {0};
  for (int c = 0; c < 8; c++) {
   int start = 0;
   for (int rep = 0; rep < XQ_SHAP_PER_CLASS; rep++) {
    int r = -1;
    for (int i = start; i < XQ_N_TEST && r < 0; i++) if (pred[2][i] == c) r = i;
    if (r < 0) { if (rep == 0) Serial.printf("%-10s no record predicted as this class\n", XQ_LABELS[c]); break; }
    start = r + 1;
    xq_preprocess(&XQ_TEST_X[r * XQ_N_FEAT], z);
    int M = xq_varying(z, var);
    xq_build_coalitions(M, 1000u + r, &SC);
    int64_t a = esp_timer_get_time();
    xq_kernel_shap(&MI, z, c, var, M, &SC, pi, shap_tick);
    int64_t b = esp_timer_get_time();
    xq_kernel_shap(&MFn, z, c, var, M, &SC, pf, shap_tick);
    int64_t d = esp_timer_get_time();
    for (int j = 0; j < XQ_N_FEAT; j++) { ai[j] = fabsf(pi[j]); af[j] = fabsf(pf[j]); }
    float o10 = xq_overlap10(af, ai, XQ_N_FEAT), rho = xq_spearman(af, ai, XQ_N_FEAT);
    int ok = o10 >= 0.8f && rho >= 0.9f;
    int tk[10], sg = 0; xq_topk(af, XQ_N_FEAT, 10, tk);
    for (int k = 0; k < 10; k++) sg += (pi[tk[k]] > 0) == (pf[tk[k]] > 0);
    double t8 = (b - a) / 1e6, t32 = (d - b) / 1e6;
    Serial.printf("%s record #%d (%s, true: %s): %d varying features, %d coalitions\n", c ? "ALERT" : "normal", r + 1,
                  XQ_LABELS[c], XQ_LABELS[XQ_TEST_Y[r]], M, SC.n);
    print_top("INT8", ai); print_top("FP32", af);
    Serial.printf("    stored class card: %s\n", XQ_EXPL_INT8[c]);
    Serial.printf("    overlap %.1f, rho %.3f, top-10 signs agree %d/10 -> %s | INT8 %.1f s, FP32 %.1f s, total %.1f s\n",
                  o10, rho, sg, ok ? "verified" : "flagged", t8, t32, t8 + t32);
    Serial.printf("SHAPCSV,%d,%d,int8", r, c); for (int j = 0; j < XQ_N_FEAT; j++) Serial.printf(",%.7g", pi[j]); Serial.println();
    Serial.printf("SHAPCSV,%d,%d,fp32", r, c); for (int j = 0; j < XQ_N_FEAT; j++) Serial.printf(",%.7g", pf[j]); Serial.println();
    done++; passed += ok; sum_t8 += t8; sum_t32 += t32; sum_rho += rho; sum_sg += sg;
    cls_done[c]++; cls_pass[c] += ok;
   }
  }
  Serial.println("\nOn-device SHAP check per class (verified / explained):");
  for (int c = 0; c < 8; c++) Serial.printf("  %-10s %d / %d\n", XQ_LABELS[c], cls_pass[c], cls_done[c]);
  if (done) Serial.printf("On-device SHAP: %d of %d records verified, mean rho %.3f, top-10 signs agree %.1f%%, mean time INT8 %.1f s, FP32 %.1f s, check %.1f s per record\n",
                          passed, done, sum_rho / done, 10.0 * sum_sg / done, sum_t8 / done, sum_t32 / done, (sum_t8 + sum_t32) / done);
  Serial.printf("SHAP memory: background %d bytes, coalitions %d bytes, regression %d bytes\n",
                (int)sizeof(XQ_BGZ), (int)sizeof(SC), (int)sizeof(XQ_A));
}

void setup() {
  Serial.begin(115200);
  delay(2000);
  Serial.println("\n========== XQ-IDS on ESP32 (v4) ==========");
  Serial.printf("Chip: %s, %d cores, %d MHz, flash %d KB\n", ESP.getChipModel(), ESP.getChipCores(),
                ESP.getCpuFreqMHz(), ESP.getFlashChipSize() / 1024);
  Serial.printf("Model parameters: INT8 %d bytes, FP32 %d bytes\n", XQ_INT8_PARAM_BYTES, XQ_FP32_PARAM_BYTES);
  Serial.printf("Free RAM before run: %d bytes\n", ESP.getFreeHeap());

  for (int m = 0; m < 5; m++) pred[m] = (uint8_t*)take((XQ_N_TEST) * sizeof(uint8_t));
  // Copies of the weights in RAM make inference faster. A large network may not fit: then the set-up reads its
  // weights from flash instead (set-ups 2 and 5), or is skipped (set-up 3, which needs an int16 copy in RAM).
  memcpy(rB1, XQ_B1, sizeof(rB1)); memcpy(rB2, XQ_B2, sizeof(rB2)); memcpy(rB3, XQ_B3, sizeof(rB3));
  memcpy(rQM1, XQ_QM1, sizeof(rQM1)); memcpy(rQM2, XQ_QM2, sizeof(rQM2)); memcpy(rQM3, XQ_QM3, sizeof(rQM3));
  memcpy(rSH1, XQ_SH1, sizeof(rSH1)); memcpy(rSH2, XQ_SH2, sizeof(rSH2)); memcpy(rSH3, XQ_SH3, sizeof(rSH3));
  memcpy(rFB1, XQ_FB1, sizeof(rFB1)); memcpy(rFB2, XQ_FB2, sizeof(rFB2)); memcpy(rFB3, XQ_FB3, sizeof(rFB3));
  const size_t n1 = XQ_N_FEAT * XQ_H1, n2 = XQ_H1 * XQ_H2, n3 = XQ_H2 * 8;
  rW1 = (int8_t*)try_take(n1); rW2 = (int8_t*)try_take(n2); rW3 = (int8_t*)try_take(n3);
  if (rW1 && rW2 && rW3) { memcpy(rW1, XQ_W1, n1); memcpy(rW2, XQ_W2, n2); memcpy(rW3, XQ_W3, n3);
                           M8 = (xq_i8w){rW1, rW2, rW3, rB1, rB2, rB3, rQM1, rQM2, rQM3, rSH1, rSH2, rSH3}; }
  else { free(rW1); free(rW2); free(rW3); Serial.println("Note: int8 weight copy does not fit in RAM; set-up 2 reads flash");
         M8 = (xq_i8w){XQ_W1, XQ_W2, XQ_W3, rB1, rB2, rB3, rQM1, rQM2, rQM3, rSH1, rSH2, rSH3}; }
  rFW1 = (float*)try_take(n1 * sizeof(float)); rFW2 = (float*)try_take(n2 * sizeof(float)); rFW3 = (float*)try_take(n3 * sizeof(float));
  if (rFW1 && rFW2 && rFW3) { memcpy(rFW1, XQ_FW1, n1 * sizeof(float)); memcpy(rFW2, XQ_FW2, n2 * sizeof(float)); memcpy(rFW3, XQ_FW3, n3 * sizeof(float));
                              MF = (xq_f32w){rFW1, rFW2, rFW3, rFB1, rFB2, rFB3}; }
  else { free(rFW1); free(rFW2); free(rFW3); Serial.println("Note: FP32 weight copy does not fit in RAM; set-up 5 reads flash");
         MF = (xq_f32w){XQ_FW1, XQ_FW2, XQ_FW3, rFB1, rFB2, rFB3}; }
  sW1 = (int16_t*)try_take(n1 * 2); sW2 = (int16_t*)try_take(n2 * 2); sW3 = (int16_t*)try_take(n3 * 2);
  if (sW1 && sW2 && sW3) { for (size_t i = 0; i < n1; i++) sW1[i] = XQ_W1[i];
                           for (size_t i = 0; i < n2; i++) sW2[i] = XQ_W2[i];
                           for (size_t i = 0; i < n3; i++) sW3[i] = XQ_W3[i];
                           M16 = (xq_i16w){sW1, sW2, sW3, rB1, rB2, rB3, rQM1, rQM2, rQM3, rSH1, rSH2, rSH3}; }
  else { free(sW1); free(sW2); free(sW3); have16 = 0; Serial.println("Note: int16 weight copy does not fit in RAM; set-up 3 is skipped"); }
  Serial.printf("Network: %d-%d-%d-8, free RAM after loading weights into RAM: %d bytes\n", XQ_N_FEAT, XQ_H1, XQ_H2, ESP.getFreeHeap());

  const char* names[5] = {"1 INT8 reference, flash       ", "2 INT8 optimized, int8 in RAM ",
                          "3 INT8 optimized, int16 in RAM", "4 FP32 reference, flash       ",
                          "5 FP32 optimized, RAM         "};
  double inf[5][3], pre = 0;
  for (int m = 0; m < 5; m++) {
    if (m == 2 && !have16) { for (int i = 0; i < XQ_N_TEST; i++) pred[2][i] = pred[1][i]; inf[2][0] = inf[2][1] = inf[2][2] = 0;
                             Serial.printf("%s: skipped (int16 weights do not fit in RAM)\n", names[m]); continue; }
    timed_pass(m, 500, NULL);  // warm-up
    for (int rep = 0; rep < 3; rep++) { double p; inf[m][rep] = timed_pass(m, XQ_N_TEST, &p); pre += p; }
    Serial.printf("%s: %.1f / %.1f / %.1f us per record (3 passes)\n", names[m], inf[m][0], inf[m][1], inf[m][2]);
  }
  pre /= 15.0;

  // every INT8 set-up must give the same predictions, and so must both FP32 set-ups
  int same8 = 0, same32 = 0, agree = 0;
  for (int i = 0; i < XQ_N_TEST; i++) {
    same8 += (pred[0][i] == pred[1][i]) && (pred[0][i] == pred[2][i]);
    same32 += pred[3][i] == pred[4][i];
    agree += pred[0][i] == pred[3][i];
  }
  Serial.printf("\nAll INT8 set-ups give the same class on %d of %d records\n", same8, XQ_N_TEST);
  Serial.printf("Both FP32 set-ups give the same class on %d of %d records\n", same32, XQ_N_TEST);
  metrics("INT8", pred[0]);
  metrics("FP32", pred[3]);
  Serial.printf("\nINT8 and FP32 agree on %d of %d records\n", agree, XQ_N_TEST);

  Serial.println("\n--- Example alerts (first 12 records) ---");
  for (int i = 0; i < 12; i++) {
    int c = pred[1][i];
    if (c == 0) Serial.printf("#%-3d normal traffic (Benign)            true: %s\n", i + 1, XQ_LABELS[XQ_TEST_Y[i]]);
    else Serial.printf("#%-3d ALERT %-10s why: %s | explanation %s (FP32 top-3: %s) | true: %s\n", i + 1,
                       XQ_LABELS[c], XQ_EXPL_INT8[c], XQ_EXPL_RESULT[c], XQ_EXPL_FP32[c], XQ_LABELS[XQ_TEST_Y[i]]);
  }

  shap_check();

  Serial.println("\n--- Summary for the paper ---");
  Serial.printf("Preprocessing per record: %.1f us\n", pre);
  for (int m = 0; m < 5; m++) {
    double a = (inf[m][0] + inf[m][1] + inf[m][2]) / 3;
    if (m == 2 && !have16) { Serial.printf("%s: skipped (int16 weights do not fit in RAM)\n", names[m]); continue; }
    Serial.printf("%s: %.1f us inference, %.1f us with preprocessing\n", names[m], a, a + pre);
  }
  Serial.printf("Sketch size: %d bytes, free RAM now: %d bytes, lowest free RAM: %d bytes\n",
                ESP.getSketchSize(), ESP.getFreeHeap(), ESP.getMinFreeHeap());
  Serial.println("Done. Press EN/RST to run again.");
}

void loop() {}
