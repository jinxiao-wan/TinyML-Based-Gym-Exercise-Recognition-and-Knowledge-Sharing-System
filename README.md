# Wearable Exercise Recognition

EITP40 Machine Learning for Internet of Things. Record wrist IMU data from an Arduino Nano 33 BLE Sense over Bluetooth Low Energy (BLE) and train a 1D CNN to classify bench press, overhead press, bicep curls, and lateral raises.

## 1. Get the code on Windows

Install Git, Python, and Arduino IDE. Open PowerShell and run:

```powershell
git clone https://github.com/jinxiao-wan/TinyML-Based-Gym-Exercise-Recognition-and-Knowledge-Sharing-System.git
cd TinyML-Based-Gym-Exercise-Recognition-and-Knowledge-Sharing-System
py -m pip install -r requirements.txt
```

If you already cloned the repository, open its folder, run `git pull`, then install the requirements. Run the remaining PowerShell commands from that folder.

## 2. Upload the Arduino sketch

1. Plug the Arduino into the laptop with a USB data cable.
2. In Arduino IDE, install the **Arduino Mbed OS Nano Boards** package and the **ArduinoBLE** library.
3. Open [IMU_Capture.ino](sketches/IMU_Capture/IMU_Capture.ino). Install the IMU library and set `NANO_SENSE_REV2` for your board.

   | Board | `NANO_SENSE_REV2` | IMU library |
   | --- | --- | --- |
   | Original Nano 33 BLE Sense | `0` | `Arduino_LSM9DS1` |
   | Nano 33 BLE Sense Rev2 | `1` | `Arduino_BMI270_BMM150` |

4. Select the board and USB port in Arduino IDE, then click **Upload**. Keep the default `deviceName` of `GymIMU-A`. If you use two boards, change the second board’s name to `GymIMU-B` before uploading to it.

## 3. Check Bluetooth

Leave the board plugged in for power and turn on **Settings → Bluetooth & devices → Bluetooth** in Windows. Run:

```powershell
py collect_data.py --device GymIMU-A --check-ble
```

The check prints either `BLE successfully connected` or `BLE connection failed`, then exits. It creates no CSV. If it fails, run `py collect_data.py --list-devices` and check the board’s power, name, and uploaded sketch. For untethered recording, power the Arduino from a USB power bank and repeat the check. [Board setup guide](exercises/01-setup.md)

## 4. Record the four exercises

```powershell
py collect_data.py --device GymIMU-A --samples 1000 --label bench_press_p01_s01
```

Press **Enter** at the blank prompt. Start moving when the collector prints `Recording now.` after the three-second countdown. The CSV saves automatically to `recordings/` when it reaches 1,000 samples. Press **Ctrl+C** during a take to stop early and save the samples received so far.

To switch exercises, enter a label command at the recorder prompt, then press **Enter** again at the blank prompt to start the next take.

| Exercise | Label command |
| --- | --- |
| Bench press | `label bench_press_p01_s01` |
| Overhead press | `label overhead_press_p01_s01` |
| Bicep curls | `label bicep_curl_p01_s01` |
| Lateral raises | `label lateral_raise_p01_s01` |

`p01_s01` identifies participant 01 and session 01. The label sets the filename prefix. Record one exercise per CSV, keep the same wrist and sensor orientation, and retake any recording with reported BLE gaps. Type `quit` when you finish. [Recording guide](exercises/02-collect-data.md)

## 5. Prepare the dataset and train

For a first run, record each of the four exercises in **three separate sessions**, giving you **12 CSVs**. Assign one whole session to `train`, one to `val`, and one to `test`. Keep all recordings from a session in the same split.

Create `recordings/manifest.csv` with one row per recording. Replace the example filename with the actual filename printed by the collector.

```csv
file,label,session,split
bench_press_p01_s01_20261201_090000_000001.csv,bench_press,p01_s01,train
```

Install and open Jupyter:

```powershell
py -m pip install notebook
py -m notebook
```

Open [exercise_recognition.ipynb](notebooks/exercise_recognition.ipynb). Run the dependency installation cell, then sections **1–4** to load the recordings, train the model, and evaluate it on the test session. [Dataset and training guide](exercises/03-train-and-predict.md)

## 6. Predict a new exercise and export the model

Record a fresh single-exercise CSV. In notebook section **5**, replace the example filename with your new recording:

```python
PREDICT_CSV = DATA_DIR / "your_new_recording.csv"
```

Run the cell to get one prediction per **119 consecutive rows** and a summary prediction for the whole recording. Each row has three accelerometer and three gyroscope readings. The recorder’s `--samples 1000` controls the total take length. The notebook uses the same 119-row windows for training and prediction.

Run section **6** to save the Keras model, TensorFlow Lite model, `model.h`, and label order in `model_output/`.

The Arduino streams IMU readings, and the laptop records, trains, and classifies saved CSVs. On-device inference, local training, and board-to-board weight sharing are planned. [Two-board experiment plan](exercises/03-model-plan.md)

The repository layout follows Arduino’s [GestureToEmoji tutorial](https://github.com/arduino/ArduinoTensorFlowLiteTutorials/tree/master/GestureToEmoji).
