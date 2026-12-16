# Federated Knowledge Sharing and Live Exercise Recognition

This module extends the original CNN exercise recognition system so that two Arduino Nano 33 BLE Sense Rev1 boards, each trained on two different exercises, can share knowledge over BLE and recognize all four exercises.

## 1. Changes from the Original Version

- Retained the original CNN architecture and on-device training using SGD and backpropagation.
- Moved FedAvg aggregation from the PC to the Arduino boards using direct BLE communication, with configurable federated rounds and local training epochs.
- After FedAvg, froze the trained CNN feature extractor and functionally replaced the final four-class fully connected layer (`Dense(4)`) with a **cosine-similarity-based prototype classifier**. The original 32-dimensional hidden layer is retained, and the existing output-layer parameter storage is reused for class prototypes and sample counts.
- Added BLE prototype sharing so that both boards can recognize Bench Press, Bicep Curl, Overhead Press and Lateral Raise.
- Added real-time IMU inference alongside the existing offline CSV evaluation, using the same trained model.

## 2. Workflow

```mermaid
flowchart TD
    A[Board A: local CNN training<br/>BP + BC] --> C[Direct BLE FedAvg]
    B[Board B: local CNN training<br/>SP + LR] --> C
    C --> D{More federated rounds?}
    D -->|Yes| A
    D -->|Yes| B
    D -->|No| E[Freeze shared CNN encoder<br/>Replace Dense output with prototype classifier]
    E --> F[Board A: learn BP + BC prototypes]
    E --> G[Board B: learn SP + LR prototypes]
    F --> H[Prototype sharing over BLE]
    G --> H
    H --> I[Both boards: four-class recognition]
    I --> J[Offline CSV evaluation]
    J --> K[Optional real-time IMU inference]
```

BP = Bench Press, BC = Bicep Curl, SP = Overhead Press, LR = Lateral Raise.

## 3. File Structure

| File | Description |
| --- | --- |
| `ExerciseCNN_HybridLiveMenu/ExerciseCNN_HybridLiveMenu.ino` | Arduino firmware for CNN training, prototype classification and live inference. |
| `ExerciseCNN_HybridLiveMenu/p2p_hybrid.h` | Direct BLE parameter exchange, FedAvg and prototype sharing. |
| `federate_cnn_hybrid_live_menu.py` | Runs training, knowledge sharing, CSV evaluation and optional live inference. |
| `resume_hybrid_live.py` | Resumes evaluation or live inference if the trained model is still in RAM. |

## 4. Requirements and Setup

- Two Arduino Nano 33 BLE Sense Rev1 boards and USB data cables.
- Arduino IDE with the **Arduino Mbed OS Nano Boards** package and the `ArduinoBLE` and `Arduino_LSM9DS1` libraries.
- Python 3 and the original repository's `send_window.py`, `train_on_device.py` and labeled CSV recordings.

1. Open `ExerciseCNN_HybridLiveMenu.ino` in Arduino IDE and upload it to both boards. Keep `p2p_hybrid.h` in the same sketch folder. Close Serial Monitor afterwards.
2. From the repository root, install the Python dependencies:

   ```bash
   python3 -m pip install -r requirements.txt
   python3 -m pip install pyserial
   ```

3. Ensure the labeled CSV files are in the root-level `recordings/` directory, or specify their location with `--data`.
4. Check the USB port names (macOS):

   ```bash
   ls /dev/cu.usbmodem*
   ```

## 5. Run Training and Evaluation

From the repository root, run the following command, replacing the serial ports with those of your boards:

```bash
PYTHONPATH="$PWD" python3 "Federated Knowledge Sharing_LIve/federate_cnn_hybrid_live_menu.py" \
  --port-a /dev/cu.usbmodem11101 \
  --port-b /dev/cu.usbmodem11201 \
  --rounds 2 \
  --local-epochs 2 \
  --live-menu
```

- `--rounds`: number of FedAvg rounds.
- `--local-epochs`: number of CNN training epochs per board in each round.
- `--live-menu`: enables live inference after CSV evaluation; omit for offline evaluation only.

For a shorter demonstration, set both `--rounds` and `--local-epochs` to `1`. Prototype learning and sharing still run. Evaluation results are saved in `model_output/`.

## 6. Real-Time Inference

After training and evaluation, the terminal displays `Live board [A/B/q]:`.

- Enter `A` or `B` to start live inference on the selected board.
- Perform an exercise with the board positioned as during data collection.
- Press `Ctrl+C` to stop live inference and return to the menu, or enter `q` to exit.

Example: `A: LIVE Overhead Press | score 39.9%`. The score is the model's classification confidence score, not measured accuracy.

## 7. Resume Inference Without Retraining

If BLE sharing succeeded but evaluation was interrupted, try the following command without resetting or unplugging either board:

```bash
PYTHONPATH="$PWD" python3 "Federated Knowledge Sharing_LIve/resume_hybrid_live.py" \
  --port-a /dev/cu.usbmodem11101 \
  --port-b /dev/cu.usbmodem11201
```

Enter `T` for CSV evaluation, `L` for the live inference menu or `q` to exit. Recovery requires the trained shared model to remain in RAM; if a board resets or loses power, retraining is required. Use the same `--data` directory as during training.
