# TinyML-Based Gym Exercise Recognition and Knowledge Sharing System

EITP40 — Machine Learning for Internet of Things, Lund University

We use two Arduino Nano 33 BLE Sense boards to recognize four gym exercises. Each board trains on two classes locally. Through Bluetooth Low Energy (BLE), both boards share knowledge and learn to recognize all four exercises.

## Project pipeline

1. Collect wrist IMU data through BLE.
2. Split recordings into training, validation and test windows.
3. Train softmax and CNN models directly on Arduino.
4. Share CNN parameters using Federated Averaging (FedAvg).
5. Learn and exchange class prototypes.
6. Evaluate both boards and perform live recognition.

## 1. Setup

Install Python, Git and Arduino IDE.

```powershell
git clone https://github.com/jinxiao-wan/TinyML-Based-Gym-Exercise-Recognition-and-Knowledge-Sharing-System.git
cd TinyML-Based-Gym-Exercise-Recognition-and-Knowledge-Sharing-System
py -m pip install -r requirements.txt
```

In Arduino IDE, install Arduino Mbed OS Nano Boards, ArduinoBLE and the IMU library for your board. Set `NANO_SENSE_REV2` to match the hardware in sketches that provide this setting.

| Board | Setting | IMU library |
| --- | --- | --- |
| Nano 33 BLE Sense | 0 | Arduino_LSM9DS1 |
| Nano 33 BLE Sense Rev2 | 1 | Arduino_BMI270_BMM150 |

## 2. Data collection

Upload [IMU_Capture.ino](sketches/IMU_Capture/IMU_Capture.ino).

```powershell
py collect_data.py --device GymIMU-A --duration 60 --label bench_press_p01_s01
```

Press Enter to start recording. Data are saved in `recordings/`.

The project dataset contains 16 recordings (four participants, four exercises, 60 seconds each). Each sample contains three acceleration and three angular velocity values.

The original CSV files are included in `data/data/`. Use `--data data/data` to train on them.

The training scripts create non-overlapping 119 × 6 windows and split them into approximately 50% training, 25% validation and 25% testing.

| Label | Exercise | Local board |
| --- | --- | --- |
| 0 | Bench press (BP) | A |
| 1 | Shoulder press (SP) | B |
| 2 | Bicep curl (BC) | A |
| 3 | Lateral raise (LR) | B |

## 3. On-device training

The PC prepares and sends labeled windows through USB serial. Forward propagation, gradient calculation and SGD updates run on the Arduino.

| Model | Input | Parameters | Learning rate |
| --- | --- | ---: | ---: |
| Softmax | 12 mean and standard deviation features | 52 | 0.1 |
| 1D CNN | 119 × 6 IMU window | 3,060 | 0.003 |

Upload the corresponding sketch and close Arduino Serial Monitor before running the Python script.

**Softmax:** [OnDeviceLearningCheck.ino](sketches/OnDeviceLearningCheck/OnDeviceLearningCheck.ino)

```powershell
py train_on_device.py --port COM7 --data data/data --epochs 20
```

**CNN:** [ExerciseCNN.ino](sketches/ExerciseCNN/ExerciseCNN.ino)

```powershell
py train_cnn.py --port COM7 --data data/data --epochs 20
```

Replace COM7 with your board's serial port.

## 4. Federated learning and prototype sharing

The final implementation is in [3_Federated Knowledge Sharing_LIve](3_Federated%20Knowledge%20Sharing_LIve/).

- Both boards start with identical CNN parameters and train on their assigned classes.
- Board A receives Board B's parameters over BLE, calculates the weighted average and sends the shared model back.
- After FedAvg, the shared CNN feature extractor is frozen.
- Each board averages its local 32-dimensional feature vectors to create class prototypes.
- Both boards exchange prototypes over BLE and classify new samples using cosine similarity.

The PC coordinates training, but model updates, parameter averaging and prototype sharing take place on the boards. No raw training data are exchanged between boards.

Upload [ExerciseCNN_HybridLiveMenu.ino](3_Federated%20Knowledge%20Sharing_LIve/ExerciseCNN_HybridLiveMenu/ExerciseCNN_HybridLiveMenu.ino) to both boards. From the repository root, run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
py "3_Federated Knowledge Sharing_LIve/federate_cnn_hybrid_live_menu.py" --port-a COM3 --port-b COM7 --data data/data --rounds 2 --local-epochs 2 --live-menu
```

Replace the COM ports with your board ports. The script trains both boards, performs direct BLE sharing and evaluates them on the same four-class test set.

Results are saved under `model_output/`, including metrics, predictions, training history and BLE transfer information.

## 5. Evaluation

Initial FedAvg increased four-class test accuracy from approximately 25% to 30.4%. Prototype sharing produced the following results:

| Model | Board A accuracy | Board A macro-F1 | Board B accuracy | Board B macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Local prototype | 49.4% | 0.344 | 50.6% | 0.361 |
| Shared prototype | 87.3% | 0.873 | 87.3% | 0.873 |

The CNN parameter table contains 12,240 bytes, while the prototype table contains 528 bytes. These are parameter sizes, not total BLE traffic.

## 6. Live recognition

After training and sharing, select A or B in the live menu to start prediction. Each board collects 119 IMU samples, extracts features and predicts the exercise directly on the device. The result is displayed through serial communication.

Press Ctrl+C to stop live prediction or q to quit the menu. Trained parameters are stored in RAM and are lost when the board resets.

[Video demonstration](https://drive.google.com/file/d/1DSl5difEnavbD--YHX4q3QGtH5WaI4Wz/view?usp=drive_link)

## Limitations

Training and test windows may come from the same recording session. Independent recordings are needed to better evaluate generalization.

## Team

Yingnan Cui, Yini Wu, Jinxiao Wan, Mohsin Ahmad
