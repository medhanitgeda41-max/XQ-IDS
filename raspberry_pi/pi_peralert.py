"""XQ-IDS on the Raspberry Pi: per-alert explanation check and SHAP time.

For each alert, KernelSHAP explains the predicted-class probability with the INT8 model
and the FP32 model (same random coalitions), and the script checks whether the two
explanations agree (top-10 overlap >= 0.8 and Spearman rho >= 0.9, the XQ-IDS
gate), whether the top-10 features push in the same direction, and how long it takes.

Usage (inside device_files/, the same folder as pi_benchmark.py):
    python3 pi_peralert.py          (5 alerts per class = 40 alerts, about 2 minutes)
    python3 pi_peralert.py 25       (25 alerts per class = 200 alerts, about 5-10 minutes)
    python3 pi_peralert.py all 1600 (all 5,000 test records, 1,600 coalitions only, about 30 minutes)
It prints a summary and writes pi_peralert_results.csv.
"""
import time, json, warnings, sys
import numpy as np
from scipy.stats import spearmanr
import shap

warnings.filterwarnings("ignore")
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter


class TFL:
    """Quantizes the float input and dequantizes the INT8 output, as in XQ-IDS."""
    def __init__(self, path):
        self.it = Interpreter(model_path=path, num_threads=1)
        self.b = None

    def predict(self, x, chunk=40000):
        x = np.asarray(x, dtype="float32")
        out = []
        for s in range(0, len(x), chunk):
            xb = x[s:s + chunk]
            if self.b != len(xb):
                i = self.it.get_input_details()[0]
                self.it.resize_tensor_input(i["index"], [len(xb), x.shape[1]])
                self.it.allocate_tensors()
                self.b = len(xb)
            i = self.it.get_input_details()[0]
            o = self.it.get_output_details()[0]
            if i["dtype"] == np.int8:
                sc, zp = i["quantization"]
                xb = np.clip(np.round(xb / sc + zp), -128, 127).astype(np.int8)
            self.it.set_tensor(i["index"], xb)
            self.it.invoke()
            r = self.it.get_tensor(o["index"])
            if o["dtype"] == np.int8:
                sc, zp = o["quantization"]
                r = (r.astype("float32") - zp) * sc
            out.append(r)
        return np.concatenate(out)


X = np.load("test_X.npy").astype("float32")
y = np.load("test_y_8.npy")
BG = np.load("background.npy").astype("float32")
labels = json.load(open("labels_8.json"))
q = TFL("model_int8_8.tflite")
f = TFL("model_fp32_8.tflite")
pred = q.predict(X).argmax(1)


def kshap(model, x1, c, seed, ns):
    np.random.seed(seed)
    fn = lambda z: model.predict(z)[:, c]
    return np.asarray(shap.KernelExplainer(fn, BG).shap_values(x1, nsamples=ns, l1_reg=False, silent=True))[0]


def top(v, k):
    return set(np.argsort(-v)[:k])


ARG = sys.argv[1] if len(sys.argv) > 1 else "5"
PER_CLASS = 10 ** 9 if ARG == "all" else int(ARG)
NSL = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [400, 1600]
rng = np.random.default_rng(0)
rows = []
for ns in NSL:
    t_start = time.time(); n_done = 0
    for c in range(8):
        idx = np.where(pred == c)[0]
        for r in rng.choice(idx, min(PER_CLASS, len(idx)), replace=False):
            x1 = X[r:r + 1]
            seed = 1000 + int(r)
            t0 = time.perf_counter()
            sq = kshap(q, x1, c, seed, ns)          # the explanation the gateway would show
            t_int8 = time.perf_counter() - t0
            t0 = time.perf_counter()
            sf = kshap(f, x1, c, seed, ns)          # FP32 explanation of the same alert
            t_fp32 = time.perf_counter() - t0
            A, B = np.abs(sf), np.abs(sq)
            tk = np.argsort(-A)[:10]
            o10 = len(top(A, 10) & top(B, 10)) / 10
            rho = spearmanr(A, B).correlation
            rows.append({"nsamples": ns, "class": labels[c], "O10": o10, "rho": rho,
                         "passes_gate": o10 >= 0.8 and rho >= 0.9,
                         "sign_top10": float(np.mean(np.sign(sf[tk]) == np.sign(sq[tk]))),
                         "int8_shap_seconds": t_int8, "fp32_shap_seconds": t_fp32,
                         "verify_seconds": t_int8 + t_fp32})
            n_done += 1
            if n_done % 250 == 0:
                print(f"  {ns} coalitions: {n_done} records done ({time.time()-t_start:.0f} s)", flush=True)
    print(f"done: {ns} coalitions", flush=True)

import csv
with open("pi_peralert_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("\n=== Per-record explanation check on this Raspberry Pi ===")
for ns in NSL:
    R = [r for r in rows if r["nsamples"] == ns]
    print(f"{ns} coalitions: {len(R)} records | pass gate {sum(r['passes_gate'] for r in R)}/{len(R)} | "
          f"mean rho {np.mean([r['rho'] for r in R]):.3f} | sign agreement {np.mean([r['sign_top10'] for r in R]):.3f} | "
          f"SHAP time per alert: INT8 {np.mean([r['int8_shap_seconds'] for r in R]):.3f} s, "
          f"FP32 {np.mean([r['fp32_shap_seconds'] for r in R]):.3f} s, "
          f"both (full check) {np.mean([r['verify_seconds'] for r in R]):.3f} s")
NS_LAST = NSL[-1]
A = [r for r in rows if r["nsamples"] == NS_LAST and r["class"] != "Benign"]
print(f"\nAlerts only (records predicted as an attack), {NS_LAST} coalitions: {len(A)} | "
      f"pass gate {sum(r['passes_gate'] for r in A)}/{len(A)} | "
      f"full check {np.mean([r['verify_seconds'] for r in A]):.3f} s per alert")
print(f"\nRecords passing the gate per predicted class ({NS_LAST} coalitions):")
for c in labels:
    R = [r for r in rows if r["nsamples"] == NS_LAST and r["class"] == c]
    print(f"  {c:11s} {sum(r['passes_gate'] for r in R)}/{len(R)}")
print("Results saved to pi_peralert_results.csv")
