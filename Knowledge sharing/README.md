# Prototype-Based Federated Knowledge Sharing over BLE

## Overview

This module extends the TinyML gym exercise recognition system with direct peer-to-peer knowledge sharing between two Arduino Nano 33 BLE Sense boards. Each board initially learns two different exercise classes. The boards then exchange class-specific feature prototypes over Bluetooth Low Energy (BLE), enabling both devices to recognize all four exercises without exchanging raw training recordings over BLE.

Unlike full-model weight averaging, this approach retains the existing class prototypes and adds the prototypes learned by the other board. The PC supplies recorded IMU windows over USB, controls the experiment and collects evaluation results; prototype exchange and merging take place directly on the Arduino boards.

## Method

The two boards use an identical, deterministically initialized and frozen CNN feature extractor. Each IMU window is mapped to a 32-dimensional embedding. During local learning, the device accumulates L2-normalized embeddings and sample counts for its assigned classes. Classification uses cosine similarity to the learned class prototypes; classes not yet learned are excluded from prediction.

| Board A (BLE Central) | Board B (BLE Peripheral) |
| --- | --- |
| Bench Press (BP) | Overhead Press (SP) |
| Bicep Curl (BC) | Lateral Raise (LR) |

```mermaid
flowchart TD
    A[Board A: BP and BC recordings] --> AL[Local prototype learning]
    B[Board B: SP and LR recordings] --> BL[Local prototype learning]
    AL --> M[Board A: merge class prototypes over direct BLE]
    BL --> M
    M --> AF[Board A: four-class prototype table]
    M --> BF[Board B: four-class prototype table]
```

Board A retrieves Board B's prototype table, merges the non-overlapping classes, sends the combined table back to Board B and verifies the transferred data. Both devices then use the same four-class table. The current merge procedure assumes disjoint local class sets.

The complete table contains four 32-dimensional prototype accumulators and four sample counts, represented as 132 float32 values (528 bytes). The two unique local class entries contain 264 bytes of information. These figures describe parameter payload sizes, not the total BLE traffic, which also includes reads, acknowledgements and verification.

## Files

```text
Federated_Knowledge_Sharing/
├── ExerciseCNN_Prototype/
│   ├── ExerciseCNN_Prototype.ino
│   └── p2p_prototype.h
├── federate_cnn_prototype.py
└── README.md
```

The Python runner reuses `send_window.py` and `train_on_device.py` from the parent repository. Keep these shared files available in the repository root.

## How to Run

### 1. Prepare the boards

- Use two Arduino Nano 33 BLE Sense boards and two USB data cables.
- Install the Arduino Mbed OS Nano Boards package and the `ArduinoBLE` library in Arduino IDE.
- Open `ExerciseCNN_Prototype/ExerciseCNN_Prototype.ino` and upload the same sketch to both boards. The Python runner assigns the communication roles.
- Close any open Serial Monitor windows before running the experiment.

### 2. Prepare the Python environment and data

Run the following commands from the **repository root** (the parent directory of `Federated_Knowledge_Sharing`):

```bash
python3 -m pip install pyserial
ls /dev/cu.usbmodem*
```

The experiment expects the 16 labeled CSV recordings (four participants, four exercises each) in `Arduino/receive_ble/data`, or an equivalent directory supplied with `--data`. The original dataset loader handles windowing and class-stratified splitting with random seed 42. The validation partition is not used in this experiment.

### 3. Start the experiment

```bash
PYTHONPATH="$PWD" python3 Federated_Knowledge_Sharing/federate_cnn_prototype.py \
  --port-a /dev/cu.usbmodem11101 \
  --port-b /dev/cu.usbmodem11201 \
  --data Arduino/receive_ble/data \
  --local-epochs 1
```

Replace the example USB ports with the actual board ports. The runner resets both models, performs local prototype learning, evaluates each board, triggers direct BLE exchange, and evaluates both boards again. One pass over the local training windows is sufficient to construct the prototype accumulators.

If the runner expects `PROTO READY` but receives `CNN READY`, upload the prototype sketch to both boards. If a transfer is interrupted, reset both boards and rerun the experiment.

## Experimental Results

The recorded experiment uses 76 local training windows per board and a common test set of 79 windows spanning all four exercise classes. The following results were obtained with the prototype-based implementation:

| Metric | Board A before sharing | Board B before sharing | Board A after sharing | Board B after sharing |
| --- | ---: | ---: | ---: | ---: |
| Four-class accuracy | 49.4% | 50.6% | **87.3%** | **87.3%** |
| Macro-F1 | 0.344 | 0.361 | **0.873** | **0.873** |

Both boards correctly classified 69 of 79 test windows after sharing. Overall accuracy increased by 37.9 percentage points on Board A and 36.7 percentage points on Board B (using the displayed rounded scores).

Before sharing, each device has prototypes for only two of the four classes, so its overall four-class accuracy is naturally limited. After sharing, both devices can predict all four classes. Per-class recall and own-class accuracy should also be examined to quantify knowledge retention and acquisition.

## Output Files

Each run saves its results under `model_output/prototype_cnn_p2p_<timestamp>/`:

| File | Description |
| --- | --- |
| `metrics.json` | Accuracy, loss, macro-F1, confusion matrices and class recall |
| `own_class_metrics.json` | Accuracy on each board's originally assigned classes, before and after sharing |
| `predictions.csv` | Ground-truth labels and predicted classes for individual test windows |
| `p2p_transfer.json` | Prototype exchange configuration and verification status |


