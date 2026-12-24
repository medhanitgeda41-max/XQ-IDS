#!/usr/bin/env python3
"""XQ-IDS on the Raspberry Pi: accuracy check, latency, size, memory, demo alerts, SHAP time.

Usage (inside device_files/ from notebooks/XQ_IDS_Formal.ipynb):
    python3 pi_benchmark.py            # everything
    python3 pi_benchmark.py --no-shap  # skip the (slow) SHAP timing
Writes pi_results.csv, pi_demo.txt and pi_info.json.
"""
import argparse, json, os, platform, statistics, subprocess, time
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
    RUNTIME = "ai-edge-litert"
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
        RUNTIME = "tflite-runtime"
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
        RUNTIME = "tensorflow"

try:
    import psutil
    def rss_mb(): return psutil.Process().memory_info().rss / 1e6
except ImportError:
    import resource
    def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=".")
ap.add_argument("--tasks", default="8")
ap.add_argument("--n-latency", type=int, default=1000)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--no-shap", action="store_true")
args = ap.parse_args()
D = args.dir
TASKS = [int(t) for t in args.tasks.split(",")]


def temp_c():
    try:
        out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=5).stdout
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        try:
            return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
        except Exception:
            return float("nan")


class Model:
    """A .tflite model that takes scaled float rows and returns float class probabilities."""
    def __init__(self, path, threads=1):
        self.it = Interpreter(model_path=path, num_threads=threads)
        self.it.allocate_tensors()
        self._details(); self.batch = 1

    def _details(self):
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]

    def _run(self, xb):
        if self.batch != len(xb):
            self.it.resize_tensor_input(self.inp["index"], [len(xb), xb.shape[1]])
            self.it.allocate_tensors(); self._details(); self.batch = len(xb)
        if self.inp["dtype"] == np.int8:
            sc, zp = self.inp["quantization"]
            xb = np.clip(np.round(xb / sc + zp), -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], xb)
        self.it.invoke()
        o = self.it.get_tensor(self.out["index"])
        if self.out["dtype"] == np.int8:
            sc, zp = self.out["quantization"]
            o = (o.astype(np.float32) - zp) * sc
        return o

    def predict(self, x, chunk=2048):
        x = np.asarray(x, dtype=np.float32)
        return np.concatenate([self._run(x[s:s + chunk]) for s in range(0, len(x), chunk)])


def macro_f1(y, p, C):
    f1s = []
    for c in range(C):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


X = np.load(os.path.join(D, "test_X.npy")).astype(np.float32)
info = {"model": open("/proc/device-tree/model").read().strip("\x00") if os.path.exists("/proc/device-tree/model") else platform.machine(),
        "python": platform.python_version(), "runtime": RUNTIME, "os": platform.platform(),
        "cpu_count": os.cpu_count(), "test_rows": int(len(X))}
print(json.dumps(info, indent=1))

rows = []
for T in TASKS:
    y = np.load(os.path.join(D, f"test_y_{T}.npy"))
    labels = json.load(open(os.path.join(D, f"labels_{T}.json")))
    for kind in ("fp32", "int8"):
        path = os.path.join(D, f"model_{kind}_{T}.tflite")
        mem0 = rss_mb()
        m = Model(path)
        p = m.predict(X).argmax(1)
        mem1 = rss_mb()
        acc = float(np.mean(p == y)); f1 = macro_f1(y, p, len(labels))
        # single-record latency
        lat_runs = []
        for r in range(args.repeats):
            for i in range(50):                       # warm-up, not timed
                m.predict(X[i:i + 1])
            t_start = temp_c(); ts = []
            for i in range(args.n_latency):
                xi = X[i % len(X): i % len(X) + 1]
                t0 = time.perf_counter(); m.predict(xi); ts.append((time.perf_counter() - t0) * 1000)
            ts.sort()
            lat_runs.append({"mean": statistics.mean(ts), "median": statistics.median(ts),
                             "p95": ts[int(0.95 * len(ts)) - 1], "temp": t_start})
        row = {"task": T, "model": kind.upper(), "size_kB": os.path.getsize(path) / 1024,
               "accuracy": acc, "macro_f1": f1,
               "latency_mean_ms": statistics.mean(r["mean"] for r in lat_runs),
               "latency_mean_ms_sd": statistics.pstdev(r["mean"] for r in lat_runs),
               "latency_median_ms": statistics.mean(r["median"] for r in lat_runs),
               "latency_p95_ms": statistics.mean(r["p95"] for r in lat_runs),
               "throughput_rows_per_s": 1000 / statistics.mean(r["mean"] for r in lat_runs),
               "memory_increase_MB": mem1 - mem0, "process_memory_MB": mem1,
               "temp_C_start": lat_runs[0]["temp"], "temp_C_end": temp_c()}
        rows.append(row)
        print(f"[{T}-class {kind.upper()}] acc={acc:.4f} macroF1={f1:.4f} size={row['size_kB']:.1f} kB "
              f"latency={row['latency_mean_ms']:.3f} ms (p95 {row['latency_p95_ms']:.3f}) mem={mem1:.0f} MB")

# demo alerts with verified / flagged explanations (8-class if available)
demo_T = 8 if 8 in TASKS else TASKS[0]
labels = json.load(open(os.path.join(D, f"labels_{demo_T}.json")))
vpath = os.path.join(D, f"verification_{demo_T}.json")
verif = json.load(open(vpath)) if os.path.exists(vpath) else {}
m = Model(os.path.join(D, f"model_int8_{demo_T}.tflite"))
y = np.load(os.path.join(D, f"test_y_{demo_T}.npy"))
lines = []
shown = set()
for i in range(len(X)):
    c = int(m.predict(X[i:i + 1]).argmax(1)[0]); name = labels[c]
    if name in shown or name.lower() == "benign":
        continue
    shown.add(name)
    tag = {"verified": "explanation verified", "flagged": "explanation flagged: less reliable"}.get(verif.get(name), "no verification entry")
    lines.append(f"ALERT: {name:<12} (true: {labels[int(y[i])]:<12}) -> {tag}")
    if len(shown) == len(labels) - 1:
        break
open(os.path.join(D, "pi_demo.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# SHAP time per alert on the Pi (INT8 model)
if not args.no_shap:
    try:
        import shap
        bg = np.load(os.path.join(D, "background.npy"))
        expl = shap.KernelExplainer(m.predict, bg)
        times = []
        for i in range(10):
            t0 = time.perf_counter(); expl.shap_values(X[i:i + 1], nsamples=400, l1_reg=False, silent=True)
            times.append(time.perf_counter() - t0)
        info["shap_seconds_per_alert_mean"] = statistics.mean(times)
        info["shap_seconds_per_alert_sd"] = statistics.pstdev(times)
        print(f"SHAP time per alert (INT8, {demo_T}-class, nsamples=400, background {len(bg)}): "
              f"{statistics.mean(times):.2f} s")
    except ImportError:
        print("shap is not installed: skipped SHAP timing (pip install shap, or run with --no-shap)")

import csv
with open(os.path.join(D, "pi_results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
json.dump(info, open(os.path.join(D, "pi_info.json"), "w"), indent=1)
print("\nSaved pi_results.csv, pi_demo.txt and pi_info.json")
