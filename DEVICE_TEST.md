# Testing the new XQ-IDS model on the Raspberry Pi and the ESP32

Do these steps **after** the Colab notebook `XQ_IDS_Formal.ipynb` has finished and you have
`xqids_formal_results.zip`.

Words used here:
- **Laptop** = your Windows laptop. Commands go in **PowerShell**.
- **Pi** = commands typed in the Pi's terminal, **after** you have logged in with `ssh` (step A2).
  The prompt then starts with `pi@raspberrypi`.

Your Pi: user `pi`, address `192.168.121.199`. If the address changed, use the new one everywhere.

---

## Part 0 · Put the files in one folder (laptop)

1. In `Downloads`, unzip `xqids_formal_results.zip`. You get a folder `xqids_formal_results` with `device_files` inside it.
2. Copy the 3 files `raspberry_pi/pi_benchmark.py`, `raspberry_pi/pi_peralert.py` and `esp32/make_esp32_headers.py` from this repository
   **into** `xqids_formal_results\device_files`.

`device_files` should now hold 14 files:
`model_int8_8.tflite, model_fp32_8.tflite, test_X.npy, test_y_8.npy, background.npy, scaler_mean.npy,
scaler_scale.npy, feature_names.json, labels_8.json, explanation_table_8.json, verification_8.json,
pi_benchmark.py, pi_peralert.py, make_esp32_headers.py`

---

## Part A · Raspberry Pi

### A1. Copy the folder to the Pi (laptop, PowerShell)
```powershell
cd $HOME\Downloads\xqids_formal_results
scp -r device_files pi@192.168.121.199:~/xqids_new
```
It asks for the Pi's password. This makes a new folder `~/xqids_new` on the Pi. Your old results in `~/xqids` stay as they are.

### A2. Log in to the Pi (laptop, PowerShell)
```powershell
ssh pi@192.168.121.199
```

### A3. Go to the folder and turn on the Python environment (Pi)
```bash
cd ~/xqids_new
source ~/xqids-env/bin/activate
```

### A4. Test 1: accuracy, speed, size, memory (Pi, about 5–10 minutes)
```bash
python3 pi_benchmark.py
```
It writes `pi_results.csv`, `pi_demo.txt` and `pi_info.json`.

### A5. Test 2: per-alert SHAP check on all 5,000 records (Pi, about 30 minutes, runs in the background)
```bash
nohup python3 pi_peralert.py all 1600 > peralert_all.log 2>&1 &
```
You can close the window; it keeps running. To see how far it is, log in again (A2, A3) and type:
```bash
tail -5 peralert_all.log
```
You can do step A6 while it runs. It is finished when the last line says `Results saved to pi_peralert_results.csv`.

### A6. Make the ESP32 files on the Pi (Pi, about 10 seconds)
The ESP32 needs two header files built from the model. The Pi can build them:
```bash
python3 make_esp32_headers.py . esp32_headers
```
It writes 3 files: `esp32_headers/xqids_model.h`, `esp32_headers/xqids_testdata.h` and `esp32_headers/xqids_shap_bg.h`
(the background records the ESP32 needs to compute SHAP itself).

Type `exit` to leave the Pi.

### A7. Copy the results back to the laptop (laptop, PowerShell)
When Test 2 has finished:
```powershell
cd $HOME\Downloads
scp pi@192.168.121.199:~/xqids_new/pi_*.csv pi@192.168.121.199:~/xqids_new/pi_*.txt pi@192.168.121.199:~/xqids_new/pi_info.json pi@192.168.121.199:~/xqids_new/peralert_all.log .
scp -r pi@192.168.121.199:~/xqids_new/esp32_headers .
```

---

## Part B · ESP32

### B1. Put the header files into the sketch (laptop)
1. Open the folder `esp32/xqids_esp32_v4` of this repository. It holds `xqids_esp32_v4.ino`, `xqids_core.h`, `xqids_fast.h`, `xqids_shap.h`.
2. Copy `xqids_model.h`, `xqids_testdata.h` and `xqids_shap_bg.h` from `Downloads\esp32_headers` into `xqids_esp32_v4`.
   The folder now has 7 files.

The program reads the network size and the number of features from `xqids_model.h`, so it works with any model the notebook selects.

### B2. Upload (Arduino IDE)
1. Open `xqids_esp32_v4\xqids_esp32_v4.ino` in Arduino IDE.
2. **Tools → Board → ESP32 Dev Module**.
3. **Tools → Partition Scheme → Huge APP (3MB No OTA/1MB SPIFFS)**.
4. **Tools → Port** → the COM port of the ESP32.
5. Press **Upload** (the arrow).

### B3. Read the result
1. **Tools → Serial Monitor**, set **115200 baud**.
2. Press the **EN/RST** button on the ESP32.
3. Wait about **30 minutes** until it prints `Done`:
   - first about 2 minutes: accuracy and speed;
   - then about 27 minutes: **on-device SHAP check**. The ESP32 explains **5 records of each class (40 records)** itself,
     with INT8 and FP32, and prints `verified` or `flagged` for each (about 40 s per record), then a summary per class.
     Lines starting with `SHAPCSV` hold the raw SHAP values: keep them.
4. Select all the text in the Serial Monitor (Ctrl+A, Ctrl+C), paste it into a text file and save it as `esp32_output.txt`.

---

## What to send back
- From the Pi: `pi_results.csv`, `pi_demo.txt`, `pi_info.json`, `pi_peralert_results.csv`, `peralert_all.log`
- From the ESP32: `esp32_output.txt`

## If something goes wrong
- `ssh: Could not resolve` or it hangs: the Pi's address changed. Check it on your router or on the Pi with `hostname -I`.
- `No such file`: you are in the wrong folder. On the Pi type `cd ~/xqids_new`; on the laptop `cd $HOME\Downloads`.
- `ModuleNotFoundError`: you forgot `source ~/xqids-env/bin/activate` (A3).
- Arduino: `xqids_model.h` or `xqids_shap_bg.h: No such file`: step B1 was skipped or a file is missing.
- Arduino: "Sketch too big": step B2.3 (Partition Scheme) was skipped.
