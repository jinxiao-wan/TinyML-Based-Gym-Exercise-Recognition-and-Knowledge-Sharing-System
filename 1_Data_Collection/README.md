# 1. Data Collection

This folder contains the scripts used to collect 6-axis IMU data (accelerometer + gyroscope) from the **Arduino Nano 33 BLE Sense** via Bluetooth Low Energy (BLE).

## Files

- `IMU_BLE_Sender/IMU_BLE_Sender.ino`: Arduino sketch that reads IMU data and broadcasts CSV-formatted strings over BLE.
- `BLE_Data_Collector.py`: Python script that connects to the board over BLE and saves incoming data into a `.csv` file.

## Procedure

1. Flash `IMU_BLE_Sender.ino` to the Arduino Nano 33 BLE Sense.
2. Power the board with a power bank so it can be strapped to the wrist.
3. Turn on Bluetooth on the PC (do **not** manually pair the board in Windows settings).
4. Run the receiver script from the repository root:
   ```bash
   python 1_Data_Collection/BLE_Data_Collector.py
   ```
5. Perform each exercise for 1–2 minutes while keeping the board tightly fixed at the same wrist position.
6. Save and rename the recorded CSV file.

## Exercise Labels & Naming

Four exercises were collected from 4 team members (16 CSV files in total):

| Code | Exercise |
| :--- | :--- |
| **BP** | Bench Press |
| **SP** | Overhead Press |
| **BC** | Bicep Curl |
| **LR** | Lateral Raise |

- **File naming format:** `<person> <code>.csv` (e.g., `jinxiao BC.csv`, `mohsin LR.csv`)

## Notes

- `while (!Serial);` is commented out in the Arduino sketch so the board can run when powered by a power bank without a PC serial connection.
- Keep sensor placement and strapping tightness consistent across all recordings.
- Close any open Arduino Serial Monitor before running the Python BLE receiver.
- We used BLE instead of a USB cable because the USB cable was too short and restricted natural exercise movements. Powering the board via a power bank allowed unrestricted wrist motion during data collection.
