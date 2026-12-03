# Wearable Exercise Recognition

Our EITP40 project uses an Arduino Nano 33 BLE Sense to record wrist motion and classify four gym exercises.

## 1. Set up on Windows

Install Git, Python, and Arduino IDE. In PowerShell, run:

```powershell
git clone https://github.com/jinxiao-wan/TinyML-Based-Gym-Exercise-Recognition-and-Knowledge-Sharing-System.git
cd TinyML-Based-Gym-Exercise-Recognition-and-Knowledge-Sharing-System
py -m pip install -r requirements.txt
```

Already cloned it? Run `git pull` from the project folder instead, then install the requirements.

## 2. Upload the Arduino sketch

1. Plug the board into your laptop with a USB data cable.
2. In Arduino IDE, install **Arduino Mbed OS Nano Boards**, **ArduinoBLE**, and the IMU library for your board.
3. Open [IMU_Capture.ino](sketches/IMU_Capture/IMU_Capture.ino) and set `NANO_SENSE_REV2`.

   | Board | Setting | IMU library |
   | --- | --- | --- |
   | Nano 33 BLE Sense Rev2 | `1` | `Arduino_BMI270_BMM150` |
   | Original Nano 33 BLE Sense | `0` | `Arduino_LSM9DS1` |

4. Select your board and USB port, then click **Upload**.

## 3. Check Bluetooth

Keep the board powered and turn on Bluetooth in Windows. In PowerShell, run:

```powershell
py collect_data.py --device GymIMU-A --check-ble
```

Wait for `BLE successfully connected`. This check creates no CSV. If it fails, run `py collect_data.py --list-devices` to check the board name.

## 4. Record the exercises

```powershell
py collect_data.py --device GymIMU-A --duration 60 --label bench_press_p01_s01
```

Press **Enter** and start exercising when you see `Recording now.` Each take stops after one minute and saves automatically to `recordings/`. Keep the board on the same wrist and in the same position.

To switch exercises, type `label` followed by the new name, such as `label bicep_curl_p01_s01`. Then press **Enter** at the blank prompt to start the next take.

| Exercise | Class label |
| --- | --- |
| Bench press | `bench_press` |
| Overhead press | `overhead_press` |
| Bicep curls | `bicep_curl` |
| Lateral raises | `lateral_raise` |

## 5. Train and predict

1. Record **one minute per exercise**, one CSV each.
2. Create `recordings/manifest.csv` with these four rows. Replace the example filenames with yours.

   ```csv
   file,label
   bench_press.csv,bench_press
   overhead_press.csv,overhead_press
   bicep_curl.csv,bicep_curl
   lateral_raise.csv,lateral_raise
   ```

   The notebook splits each CSV in order into **50% training, 25% validation, and 25% test** before making windows.

3. Open Jupyter from the project folder.

   ```powershell
   py -m pip install notebook
   py -m notebook
   ```

4. Open [exercise_recognition.ipynb](notebooks/exercise_recognition.ipynb). Run the install cell and sections **1–4** to train and evaluate.
5. In section **5**, set `PREDICT_CSV = DATA_DIR / "your_new_recording.csv"` and run the cell. The model uses **119 rows per prediction**. Run section **6** to export the model to `model_output/`.

## 6. Check one training update on the Arduino

1. Upload [OnDeviceLearningCheck.ino](sketches/OnDeviceLearningCheck/OnDeviceLearningCheck.ino). Close Arduino Serial Monitor.
2. In [send_window.py](send_window.py), set `PORT`, `CSV_FILE`, and `LABEL` for one existing recording. Set `START_ROW` if you want to skip the pause at the start.
3. In PowerShell, run:

   ```powershell
   py -m pip install pyserial
   py send_window.py
   ```

The board prints 12 features and the four class probabilities before and after one update. The probability for the supplied label should increase. Re-upload the capture sketch when you want to collect more data over BLE.

[Board setup](exercises/01-setup.md) · [Recording guide](exercises/02-collect-data.md) · [Training guide](exercises/03-train-and-predict.md) · [Two-board plan](exercises/03-model-plan.md)

Inspired by Arduino’s [GestureToEmoji tutorial](https://github.com/arduino/ArduinoTensorFlowLiteTutorials/tree/master/GestureToEmoji).
