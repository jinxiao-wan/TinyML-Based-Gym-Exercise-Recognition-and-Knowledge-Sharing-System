# 1. Set up the board and BLE collector

1. Install Arduino Mbed OS Nano Boards in Arduino IDE. Install ArduinoBLE
   and the IMU library for your board. Use Arduino_BMI270_BMM150 for Rev2 or
   Arduino_LSM9DS1 for the original Nano 33 BLE Sense.
2. Open [IMU_Capture.ino](../sketches/IMU_Capture/IMU_Capture.ino). Set
   `NANO_SENSE_REV2` to 1 for Rev2 or 0 for the original board. For two boards,
   upload with a different `deviceName` on each, e.g. `GymIMU-A` and `GymIMU-B`.
3. Connect by USB to upload the sketch. For wireless recording, keep the board
   powered with a suitable portable supply, such as a USB power bank.
4. Enable Bluetooth on Windows. In PowerShell, run
   `py -m pip install -r requirements.txt` from the repository root.
5. Run `py collect_data.py --list-devices`. Choose the advertised name or
   address. Python handles the BLE connection when a take starts.

To check the connection without collecting samples, run
`py collect_data.py --device GymIMU-A --check-ble`. It connects, verifies
the capture service, disconnects, and prints a single success or failure line.

If the board is missing, verify board power, the uploaded sketch, and the
selected IMU library. The onboard LED lights continuously if initialization fails.
