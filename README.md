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

## 5. Observe repeated training updates on the Arduino

1. Upload [OnDeviceLearningCheck.ino](sketches/OnDeviceLearningCheck/OnDeviceLearningCheck.ino). Close Arduino Serial Monitor.
2. In [send_window.py](send_window.py), set `PORT` and `CSV_FILE` for one existing recording. Use `LABEL = 0` for bench press, `1` for overhead press, `2` for bicep curls, or `3` for lateral raises. Set `START_ROW` to skip any pause at the start.
3. In PowerShell, run:

   ```powershell
   py -m pip install pyserial
   py send_window.py
   ```

Python sends 119 labeled IMU rows over USB. The Arduino calculates the features and updates its weights. The script defaults to five updates on the same 119 rows. Change `UPDATES` to run more steps, or set `ROW_STEP = 119` for consecutive windows. Each update prints the four probabilities before and after, then the four biases and all 48 weights. `Weights 0` through `Weights 3` follow the label order above. Each row has six mean weights followed by six standard-deviation weights, in IMU axis order. Reset the board to start from zero weights. Re-upload the capture sketch when you want to collect more data over BLE.

## 6. Train and test the full dataset on one Arduino

Upload the latest learning sketch from step 5 and close Serial Monitor.
Extract the 16 CSVs directly into `recordings/`. Keep names like
`jinxiao BC.csv`. The codes are BP (bench press), SP (shoulder/overhead
press), BC (bicep curl), and LR (lateral raise).

```powershell
py -m pip install pyserial
py train_on_device.py --port COM5 --epochs 5
```

Replace `COM5` with your Arduino port. The script starts from zero weights.
It shuffles 119-row training windows and sends them over USB. The Arduino
calculates the features and makes one SGD update per training window.

The script cuts each recording into non-overlapping 119-row windows. It
shuffles windows from all four people within each exercise, then splits them
into about 50% training, 25% validation, and 25% testing (seed 42). Each
window goes into one split. Windows from the same person or recording can
appear in different splits, so this measures performance on held-out
windows from the same dataset.

The board predicts without updating during validation and testing. Run
`--epochs 1` for a quick first pass. The test uses the final epoch's model.

Look in `model_output/arduino_*/` for the training log, validation and test
predictions, epoch weight snapshots, and `metrics.json`.

## 7. Try the 1D CNN on the Arduino

Upload [ExerciseCNN.ino](sketches/ExerciseCNN/ExerciseCNN.ino) and close
Serial Monitor. Use the same `recordings/` folder as step 6.

```powershell
py train_cnn.py --port COM7 --check "recordings/jinxiao BC.csv" --label 2
py train_cnn.py --port COM7 --epochs 10
```

Replace `COM7` with your board's port. The check repeats one labeled
window five times and prints probabilities before and after each update.
The full run starts from fresh weights and uses the same shuffled split
as step 6. Look in `model_output/cnn_*/` for training, predictions, and
metrics. The board keeps its trained weights in RAM until it resets.

The sketch follows the notebook's two convolution and pooling blocks,
global average pooling, dense layer with dropout, and four-output softmax.
It uses fixed input scaling (accelerometer / 4 and gyroscope / 2000) and
one-window SGD at 0.003. The notebook uses learned normalization and
mini-batch Adam. The Arduino calculates the gradients and updates its weights.

## 8. Compare softmax and CNN

Use the same recordings for both models. Upload the matching sketch for
each script and close Serial Monitor. Run each command with seeds 42, 43,
and 44. Replace COM7 with your board's port.

```powershell
py train_on_device.py --port COM7 --epochs 30 --train-seed 42 --validation-only --output model_output/compare_val
py train_cnn.py --port COM7 --epochs 30 --train-seed 42 --validation-only --output model_output/compare_val
py compare_runs.py model_output/compare_val
```

The report shows the best validation epoch for each seed and the mean and
standard deviation across runs. If you rerun a seed, move its old run folder
out of the comparison folder first.

For the final test, keep a fresh session in a separate folder called
`fresh_recordings/`. Put one CSV per exercise there, named `fresh BP.csv`,
`fresh SP.csv`, `fresh BC.csv`, and `fresh LR.csv`. Rerun each model with
its same seed and best epoch from the validation report. For example, if
seed 42 for softmax peaked at epoch 4:

```powershell
py train_on_device.py --port COM7 --epochs 4 --train-seed 42 --fresh-test fresh_recordings --output model_output/compare_test
```

Repeat for all seeds and both models, then run
`py compare_runs.py model_output/compare_test --test`.

[Board setup](exercises/01-setup.md) · [Recording guide](exercises/02-collect-data.md) · [Two-board plan](exercises/03-model-plan.md)

The [PC training notebook](notebooks/exercise_recognition.ipynb) is an optional baseline. 

Inspired by Arduino’s [GestureToEmoji tutorial](https://github.com/arduino/ArduinoTensorFlowLiteTutorials/tree/master/GestureToEmoji).
