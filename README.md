# Wearable Exercise Recognition

EITP40 Machine Learning for Internet of Things project. We use two wrist-worn
Arduino Nano 33 BLE Sense boards to study whether a shared model can recognize
four strength-training exercises when each board trains locally on two.

The USB data collection sketch and Python recorder are included. The classifier,
on-device training, and BLE weight exchange are project milestones described
below.

## Exercises

1. [Set up the board and Python environment](exercises/01-setup.md)
2. [Record and save labeled IMU data](exercises/02-collect-data.md)
3. [Choose exercises and evaluate the shared model](exercises/03-model-plan.md)

## Quick start

Upload [IMU_Capture.ino](sketches/IMU_Capture/IMU_Capture.ino) with the correct
board revision selected in the sketch. Close Arduino Serial Monitor. On Windows:

```powershell
py -m pip install -r requirements.txt
py collect_data.py --list-ports
py collect_data.py --port COM5 --label lateral_raise --samples 1000 --output-dir recordings
```

Replace COM5 with your port. Press Enter at the recorder prompt and perform
the exercise. When sampling stops, the recorder automatically saves a new
timestamped CSV and prints its path.

The repository layout follows Arduino's
[GestureToEmoji tutorial](https://github.com/arduino/ArduinoTensorFlowLiteTutorials/tree/master/GestureToEmoji).
