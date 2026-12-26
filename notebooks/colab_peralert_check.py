# Run in Google Colab after XQ_IDS_Formal.ipynb (uses its device_files folder in Drive).
# Repeats the Raspberry Pi per-record SHAP check on the same 5,000 test records, models and seeds.
# Result reported in the paper: identical counts to the Pi in every class (4,393/5,000 records, 3,299/3,514 alerts).
# ===== Colab per-record SHAP check: same 5,000 records and method as the Raspberry Pi =====
import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "-q", "install", "shap"])
import os, json, time, numpy as np, pandas as pd, shap, warnings
import tensorflow as tf
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
from google.colab import drive; drive.mount("/content/drive")

DEV = "/content/drive/MyDrive/xqids_formal/device_files"   # folder written by Step 11
NS  = 1600                                                 # coalitions, as on the Pi

X  = np.load(f"{DEV}/test_X.npy").astype("float32")        # the same 5,000 records the Pi used
BG = np.load(f"{DEV}/background.npy").astype("float32")
labels = json.load(open(f"{DEV}/labels_8.json"))

class TFL:                                                 # same wrapper as pi_peralert.py
    def __init__(self, path):
        self.it = tf.lite.Interpreter(model_path=path, num_threads=1); self.b = None
    def predict(self, x, chunk=40000):
        x = np.asarray(x, dtype="float32"); out = []
        for s in range(0, len(x), chunk):
            xb = x[s:s + chunk]
            if self.b != len(xb):
                i = self.it.get_input_details()[0]
                self.it.resize_tensor_input(i["index"], [len(xb), x.shape[1]]); self.it.allocate_tensors(); self.b = len(xb)
            i = self.it.get_input_details()[0]; o = self.it.get_output_details()[0]
            if i["dtype"] == np.int8:
                sc, zp = i["quantization"]; xb = np.clip(np.round(xb / sc + zp), -128, 127).astype(np.int8)
            self.it.set_tensor(i["index"], xb); self.it.invoke(); r = self.it.get_tensor(o["index"])
            if o["dtype"] == np.int8:
                sc, zp = o["quantization"]; r = (r.astype("float32") - zp) * sc
            out.append(r)
        return np.concatenate(out)

q = TFL(f"{DEV}/model_int8_8.tflite"); f = TFL(f"{DEV}/model_fp32_8.tflite")
pred = q.predict(X).argmax(1)

def kshap(model, x1, c, seed):
    np.random.seed(seed)
    fn = lambda z: model.predict(z)[:, c]
    return np.asarray(shap.KernelExplainer(fn, BG).shap_values(x1, nsamples=NS, l1_reg=False, silent=True))[0]

rng = np.random.default_rng(0); rows = []; t_start = time.time()
for c in range(8):                                         # same record order as the Pi ("all")
    idx = np.where(pred == c)[0]
    for r in rng.choice(idx, len(idx), replace=False):
        seed = 1000 + int(r)
        t0 = time.perf_counter(); sq = kshap(q, X[r:r+1], c, seed); t8 = time.perf_counter() - t0
        t0 = time.perf_counter(); sf = kshap(f, X[r:r+1], c, seed); t32 = time.perf_counter() - t0
        A, B = np.abs(sf), np.abs(sq); tk = np.argsort(-A)[:10]
        o10 = len(set(np.argsort(-A)[:10]) & set(np.argsort(-B)[:10])) / 10
        rho = spearmanr(A, B).correlation
        rows.append({"record": int(r), "class": labels[c], "O10": o10, "rho": rho,
                     "passes_gate": (o10 >= 0.8) and (rho >= 0.9),
                     "sign_top10": float(np.mean(np.sign(sf[tk]) == np.sign(sq[tk]))),
                     "int8_shap_seconds": t8, "fp32_shap_seconds": t32, "verify_seconds": t8 + t32})
        if len(rows) % 250 == 0:
            print(f"{len(rows)}/5000 records ({(time.time() - t_start) / 60:.1f} min)", flush=True)

R = pd.DataFrame(rows)
R.to_csv("/content/drive/MyDrive/xqids_formal/colab_peralert_results.csv", index=False)
al = R["class"] != "Benign"
print(f"\n=== Colab, {NS} coalitions ===")
print(f"all records: {R.passes_gate.sum()}/{len(R)} pass ({R.passes_gate.mean():.1%}) | mean rho {R.rho.mean():.3f} | "
      f"signs {R.sign_top10.mean():.1%} | full check {R.verify_seconds.mean():.3f} s per record")
print(f"alerts only: {R[al].passes_gate.sum()}/{al.sum()} pass ({R[al].passes_gate.mean():.1%}) | mean rho {R[al].rho.mean():.3f}")
print("failures with rho < 0.9:", int(((~R.passes_gate) & (R.rho < 0.9)).sum()), "of", int((~R.passes_gate).sum()))
print("\nRecords passing per predicted class:")
print(R.groupby("class").passes_gate.agg(passed="sum", records="count").T.to_string())