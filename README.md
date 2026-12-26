# XQ-IDS: an INT8 IoT intrusion detector with SHAP explanations verified on edge devices

XQ-IDS detects benign traffic and seven attack families of CICIoT2023 (DDoS, DoS, Mirai, reconnaissance,
spoofing, web-based, brute force) with a small INT8-quantized MLP. Each SHAP explanation is checked against
the full-precision (FP32) model with a gate:
- top-10 feature overlap ≥ 0.8;
- Spearman ρ ≥ 0.9 on |SHAP|.

The check runs in Colab (class profiles), on a Raspberry Pi 5 (every alert) and on an ESP32 microcontroller,
which computes KernelSHAP itself.

This repository holds the code and results of the paper *"XQ-IDS: An INT8-Quantized IoT Intrusion Detection
System with SHAP Explanations Verified on Edge Devices"* (ICIICE 2027).

## Main results (from the files in `results/`)

### Detection: test set, 107,872 records, 3 seeds (17 traffic types tested on unseen capture files, 16 on the last part of their training captures)

| Model | FP32 macro-F1 | INT8 macro-F1 |
|---|---|---|
| Baseline: MLP 128-64 on the 39 raw features | 0.648 ± 0.006 | 0.591 ± 0.019 |
| **XQ-IDS: MLP 64-32 on engineered features** | 0.644 ± 0.002 | **0.627 ± 0.008** |
| LightGBM (reference, FP32 only) | 0.675 | – |

### Model size and devices
- **Model:** 4,904 parameters. INT8 file 10.0 kB, FP32 file 21.4 kB.
- **On both devices:** on 5,000 test records, the INT8 predictions match TensorFlow Lite on every record (macro-F1 0.630).
- **ESP32:** INT8 0.34 ms per record with int8 weights (5.9 kB of parameters) or 0.27 ms with int16 weights (10.6 kB); FP32 0.18 ms (19.2 kB).
- **Raspberry Pi 5:** 0.024 ms per record (INT8), 0.007 ms (FP32).

### Explanation consistency
| Platform | What is checked | Verified |
|---|---|---|
| Colab | class profiles (40 validation records per class, 400 coalitions) | 8 of 8 classes (ρ 0.971–0.998); on 40 test records per class, same verdicts (ρ 0.972–0.997) |
| Colab | every one of the same 5,000 records, 1,600 coalitions | identical to the Pi in every class: 4,393 of 5,000 records; 3,299 of 3,514 alerts; 0.35 s per record |
| Raspberry Pi 5 | every record, 1,600 coalitions | 4,393 of 5,000 records; 3,299 of 3,514 alerts (93.9%); 0.23 s per alert |
| ESP32 | 5 records per class, KernelSHAP computed on the chip, 400 coalitions | 33 of 40 records; 15.0 s per record |

The ESP32's SHAP values against Python on the same 40 records give ρ 0.833. Two Python runs with different
coalitions agree to ρ 0.825, so the ESP32 matches Python as closely as Python matches itself.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/XQ_IDS_Formal.ipynb` | The full pipeline (Colab), steps 0–12; see below |
| `notebooks/XQ_IDS_Confusion.ipynb` | Rebuilds the same split (no training) and computes the confusion matrices of the deployed model |
| `raspberry_pi/pi_benchmark.py` | Pi: accuracy, latency, size, memory, example alerts |
| `raspberry_pi/pi_peralert.py` | Pi: per-record SHAP check with INT8 and FP32 (`python3 pi_peralert.py all 1600`) |
| `notebooks/colab_peralert_check.py` | Colab: the same per-record check on the same 5,000 records and seeds, to compare with the Pi (identical counts in every class) |
| `live/` | Live test on the Pi: packet capture → CICIoT2023 extractor → features → INT8 model → per-alert SHAP check (see `live/README_LIVE.md`) |
| `esp32/make_esp32_headers.py` | Builds the ESP32 header files from the device files |
| `esp32/xqids_esp32_v4/` | Arduino sketch (plain C): INT8 and FP32 inference, speed test, on-device KernelSHAP check (`xqids_shap.h`) |
| `models/` | Deployed seed-42 models (`model_int8_8.tflite`, `model_fp32_8.tflite`), scaler, feature names, class profiles and verdicts |
| `results/colab/` | Data audit, split, feature sets, network comparison, test results, SHAP gate, leakage checks |
| `results/confusion/` | Confusion matrices of the deployed model on the full test set |
| `results/raspberry_pi/` | Pi outputs, including the per-record SHAP results for all 5,000 records |
| `results/esp32/esp32_output.txt` | Full ESP32 serial output, including the raw on-device SHAP values (`SHAPCSV` lines) |
| `results/cross_platform/` | ESP32 vs Python SHAP on the same 40 records |
| `figures/` | Figures of the paper: system (Fig. 1), test devices (Fig. 2), confusion matrix (Fig. 3), per-record explanation agreement on the Pi and ESP32 (Fig. 4) |
| `DEVICE_TEST.md` | Step-by-step commands for the Raspberry Pi and the ESP32 |

### What `XQ_IDS_Formal.ipynb` does
1. Reads every CSV file (nested folders too) and removes byte-identical copies.
2. Cleans: missing or infinite values, duplicates, and rows that appear under two attack types.
3. Builds a **leakage-aware split**:
   - traffic types with ≥ 3 capture files: whole files go to training, validation or test (70/15/15);
   - other types: each file is split by position.
4. Samples fairly across files.
5. Engineers features on training data only: drops 4 near-duplicates, adds SYN/ACK ratio, RST share, FIN share and relative size variation.
6. Compares feature sets and five networks on validation data (INT8).
7. Tests the chosen model once (3 seeds).
8. Runs the SHAP gate.
9. Exports the device files.
10. Repeats the leakage checks.

## How to reproduce
1. **Data:** download CICIoT2023 (the per-attack CSV files) from the Canadian Institute for Cybersecurity. Put it in Google Drive as `MyDrive/CICIoT2023`, one folder per attack type.
2. **Colab:** open `notebooks/XQ_IDS_Formal.ipynb`, choose a T4 GPU, and Run all. It writes everything to `MyDrive/xqids_formal`, including `device_files/`.
3. **Optional:** run `notebooks/XQ_IDS_Confusion.ipynb` for the confusion matrices.
4. **Devices:** follow `DEVICE_TEST.md`.
   - Raspberry Pi: copy `device_files/` and the two Pi scripts, then run them.
   - ESP32: build the headers on the Pi, copy them into `esp32/xqids_esp32_v4/`, then upload with the Arduino IDE (ESP32 Dev Module, partition scheme "Huge APP").

The test records (`test_X.npy`, `background.npy`, `xqids_testdata.h`) are derived from CICIoT2023 and are not
included here. The notebook regenerates them.

## Notes and limitations
- The devices replay pre-extracted CICIoT2023 records. Feature extraction from live packets is future work.
- 16 traffic types have fewer than three capture files and are split by position inside each file, not by whole file, so for them the test checks later traffic of a known capture, not an unseen capture. On the deployed seed-42 INT8 model, the 17 file-split types reach 79.6% accuracy (all attack records detected) and the 16 position-split types 57.0% (78.9% of attacks detected); see `results/colab/step9b_by_split_type_seed42.csv`.
- On these devices, INT8 saves memory, not time: both the ESP32 and the Pi's runtime are faster in FP32 for this small MLP.

## AI use
Claude (Anthropic), a large language model, helped write the code in this repository (Colab notebooks,
Raspberry Pi and ESP32 programs, including the on-device KernelSHAP) and draft the paper. The authors ran all
experiments and checked every result.

## License
See `LICENSE`.
