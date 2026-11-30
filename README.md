# Wearable Exercise Recognition

EITP40 Machine Learning for Internet of Things. Record wrist IMU data wirelessly
from an Arduino Nano 33 BLE Sense and train a 1D CNN to classify bench press,
overhead press, bicep curls, and lateral raises.

1. [Set up the Arduino and BLE collector](exercises/01-setup.md)
2. [Record labeled exercise data](exercises/02-collect-data.md)
3. [Train, evaluate, and predict from a CSV](exercises/03-train-and-predict.md)

## Quick start on Windows

Upload [IMU_Capture.ino](sketches/IMU_Capture/IMU_Capture.ino) once with Arduino
IDE. Power the board, enable Bluetooth on Windows, and run these commands
from the repository folder in PowerShell.

```powershell
py -m pip install -r requirements.txt
py collect_data.py --list-devices
py collect_data.py --device GymIMU-A --label bicep_curl_p01_s01 --samples 1000
```

Press Enter to connect. Start moving after the three-second countdown.
The collector saves a timestamped CSV in `recordings/`. Then use the
[training notebook](notebooks/exercise_recognition.ipynb) to train the model,
classify new CSVs, and export a TensorFlow Lite model and C header.

On-device inference, local training, and board-to-board weight sharing are
planned next steps. The collection and training workflow runs on the PC.
See the [two-board experiment plan](exercises/03-model-plan.md).

The repository layout follows Arduino's
[GestureToEmoji tutorial](https://github.com/arduino/ArduinoTensorFlowLiteTutorials/tree/master/GestureToEmoji).
