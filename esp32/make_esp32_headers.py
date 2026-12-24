#!/usr/bin/env python3
"""Build the ESP32 header files for XQ-IDS from the Colab outputs.

Usage:
    python3 make_esp32_headers.py <folder with the Colab outputs> [<output folder>] [<explanation table .json>]

The explanation table defaults to explanation_table_8.json in the input folder (the class profiles and verdicts
written by notebooks/XQ_IDS_Formal.ipynb); another table with the same format can be passed as the third argument.

The input folder must hold model_int8_8.tflite, model_fp32_8.tflite, scaler_mean.npy,
scaler_scale.npy, labels_8.json, explanation_table_8.json, test_X.npy and test_y_8.npy
(all written to device_files/ by notebooks/XQ_IDS_Formal.ipynb). It writes:
    xqids_model.h     INT8 and FP32 weights, quantization settings, scaler, labels, explanation table
    xqids_testdata.h  the test records (scaling undone, so the ESP32 preprocesses raw values) and labels
    xqids_shap_bg.h   background.npy for on-device SHAP (if background.npy is in the folder)

xqids_testdata.h contains CICIoT2023 records: do not redistribute it.
Requires: numpy, ai-edge-litert.
"""
import json, math, os, sys
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

src = sys.argv[1] if len(sys.argv) > 1 else "."
out = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(out, exist_ok=True)
P = lambda f: os.path.join(src, f)

X = np.load(P("test_X.npy")).astype(np.float32)
y = np.load(P("test_y_8.npy"))
mean = np.load(P("scaler_mean.npy")).astype(np.float32)
scale = np.load(P("scaler_scale.npy")).astype(np.float32)
labels = json.load(open(P("labels_8.json")))
et = json.load(open(sys.argv[3] if len(sys.argv) > 3 else P("explanation_table_8.json")))

# raw feature values: undo the scaling and the signed log transform
t = X.astype(np.float64) * scale + mean
RAW = (np.sign(t) * np.expm1(np.abs(t))).astype(np.float32)

# INT8 model: per-channel weights and TFLite-style requantization multipliers
it = Interpreter(model_path=P("model_int8_8.tflite"), experimental_preserve_all_tensors=True,
                 experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
it.allocate_tensors()
T = {d["index"]: d for d in it.get_tensor_details()}
ops = [o for o in it._get_ops_details() if o["op_name"] == "FULLY_CONNECTED"]
assert len(ops) == 3, "the ESP32 program runs MLPs with two hidden layers (three dense layers)"
qp = lambda i: (np.float32(T[i]["quantization_parameters"]["scales"]), T[i]["quantization_parameters"]["zero_points"])

def quant_mult(M):
    if M == 0:
        return 0, 0
    q, sh = math.frexp(M)
    qf = int(round(q * (1 << 31)))
    if qf == (1 << 31):
        qf //= 2; sh += 1
    return qf, sh

L = []
for o in ops:
    i_in, i_w, i_b = o["inputs"]; i_out = o["outputs"][0]
    si, zi = qp(i_in); sw, _ = qp(i_w); so, zo = qp(i_out)
    ms = [quant_mult(float(np.float64(si[0]) * np.float64(s) / np.float64(so[0]))) for s in sw]
    L.append(dict(W=it.get_tensor(i_w).astype(np.int64), B=it.get_tensor(i_b).astype(np.int64),
                  zi=int(zi[0]), zo=int(zo[0]),
                  qm=np.array([m[0] for m in ms], np.int64), sh=np.array([m[1] for m in ms], np.int64)))
s_in, z_in = qp(ops[0]["inputs"][0]); s_in = float(s_in[0]); z_in = int(z_in[0])

# FP32 model
f = Interpreter(model_path=P("model_fp32_8.tflite"), experimental_preserve_all_tensors=True)
f.allocate_tensors()
FW = [(f.get_tensor(o["inputs"][1]), f.get_tensor(o["inputs"][2]))
      for o in f._get_ops_details() if o["op_name"] == "FULLY_CONNECTED"]

def ffmt(v):
    s = "%.9g" % float(np.float32(v))
    if "e" not in s and "." not in s and "n" not in s:
        s += ".0"
    return s + "f"
carr = lambda a, fmt: ",".join(fmt(v) for v in np.asarray(a).ravel())
ifmt = lambda v: str(int(v))
dims = [L[0]["W"].shape[1]] + [l["W"].shape[0] for l in L]

m = ["// XQ-IDS model for ESP32: generated from model_int8_8.tflite and model_fp32_8.tflite",
     "// INT8 weights are per-channel symmetric; requantization follows TFLite's reference kernels.",
     "#pragma once", "#include <stdint.h>",
     f"#define XQ_N_FEAT {dims[0]}", f"#define XQ_H1 {dims[1]}", f"#define XQ_H2 {dims[2]}", f"#define XQ_N_CLASS {dims[-1]}",
     f"static const float XQ_IN_SCALE = {ffmt(s_in)};", f"static const int32_t XQ_IN_ZP = {z_in};",
     f"static const float XQ_MEAN[{dims[0]}] = {{{carr(mean, ffmt)}}};",
     f"static const float XQ_SCALE[{dims[0]}] = {{{carr(scale, ffmt)}}};"]
for k, l in enumerate(L):
    nin, nout = dims[k], dims[k + 1]
    m += [f"// layer {k+1}: {nin} -> {nout}",
          f"static const int8_t XQ_W{k+1}[{nout*nin}] = {{{carr(l['W'], ifmt)}}};",
          f"static const int32_t XQ_B{k+1}[{nout}] = {{{carr(l['B'], ifmt)}}};",
          f"static const int32_t XQ_QM{k+1}[{nout}] = {{{carr(l['qm'], ifmt)}}};",
          f"static const int32_t XQ_SH{k+1}[{nout}] = {{{carr(l['sh'], ifmt)}}};",
          f"static const int32_t XQ_ZI{k+1} = {l['zi']}; static const int32_t XQ_ZO{k+1} = {l['zo']};"]
for k, (W, b) in enumerate(FW):
    nin, nout = dims[k], dims[k + 1]
    m += [f"static const float XQ_FW{k+1}[{nout*nin}] = {{{carr(W, ffmt)}}};",
          f"static const float XQ_FB{k+1}[{nout}] = {{{carr(b, ffmt)}}};"]
m.append("static const char* const XQ_LABELS[8] = {" + ",".join('"%s"' % s for s in labels) + "};")
m.append("// Explanation table, computed offline in Colab (KernelSHAP + verification gate)")
m.append("static const char* const XQ_EXPL_RESULT[8] = {" + ",".join('"%s"' % et[c]["result"] for c in labels) + "};")
m.append("static const char* const XQ_EXPL_INT8[8] = {" + ",".join('"%s"' % ", ".join(et[c]["top_reasons_int8"]) for c in labels) + "};")
m.append("static const char* const XQ_EXPL_FP32[8] = {" + ",".join('"%s"' % ", ".join(et[c]["top_reasons_fp32"]) for c in labels) + "};")
int8_bytes = sum(l["W"].size + 4 * (l["B"].size + l["qm"].size + l["sh"].size) for l in L)
fp32_bytes = sum(4 * (W.size + b.size) for W, b in FW)
m.append(f"#define XQ_INT8_PARAM_BYTES {int8_bytes}")
m.append(f"#define XQ_FP32_PARAM_BYTES {fp32_bytes}")
open(os.path.join(out, "xqids_model.h"), "w").write("\n".join(m) + "\n")

# On-device SHAP: background records (scaling undone, like the test records) and the output quantization
if os.path.exists(P("background.npy")):
    bgz = np.load(P("background.npy")).astype(np.float64)
    tb = bgz * scale + mean
    BGRAW = (np.sign(tb) * np.expm1(np.abs(tb))).astype(np.float32)
    s_lg = float(qp(ops[2]["outputs"][0])[0][0])
    od = it.get_output_details()[0]; s_p, z_p = od["quantization"]
    sh = ["// Background records for on-device KernelSHAP (from background.npy) and INT8 output quantization",
          "#pragma once", "#include <stdint.h>", f"#define XQ_N_BG {len(BGRAW)}",
          f"static const float XQ_LOGIT_SCALE = {ffmt(s_lg)};",
          f"static const float XQ_PROB_SCALE = {ffmt(s_p)}; static const int32_t XQ_PROB_ZP = {int(z_p)};",
          f"static const float XQ_BG_RAW[{BGRAW.size}] = {{{carr(BGRAW, ffmt)}}};"]
    fn = json.load(open(P("feature_names.json"))) if os.path.exists(P("feature_names.json")) else [f"f{j}" for j in range(dims[0])]
    assert len(fn) == dims[0], "feature_names.json does not match the model"
    sh.append("static const char* const XQ_FEAT_NAMES[%d] = {%s};" % (dims[0], ",".join('"%s"' % n for n in fn)))
    open(os.path.join(out, "xqids_shap_bg.h"), "w").write("\n".join(sh) + "\n")
    print(f"Wrote xqids_shap_bg.h ({len(BGRAW)} background records)")

n = len(RAW)
td = ["// CICIoT2023 test records (raw feature values) and their 8-class labels.",
      "// Same records as test_X.npy / test_y_8.npy from the Colab run (scaling undone).",
      "#pragma once", "#include <stdint.h>", f"#define XQ_N_TEST {n}",
      f"static const float XQ_TEST_X[{n}*{dims[0]}] = {{"]
td += [carr(r, ffmt) + "," for r in RAW]
td.append("};")
td.append(f"static const uint8_t XQ_TEST_Y[{n}] = {{" + carr(y, ifmt) + "};")
open(os.path.join(out, "xqids_testdata.h"), "w").write("\n".join(td) + "\n")
print(f"Wrote xqids_model.h and xqids_testdata.h ({n} records) to {out}")
