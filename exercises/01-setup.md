# 1. Set up the hardware and software

1. Connect an Arduino Nano 33 BLE Sense by USB using a data cable.
2. In Arduino IDE, install Arduino Mbed OS Nano Boards and select your board
   and port. Install Arduino_BMI270_BMM150 for Rev2 or Arduino_LSM9DS1 for the
   original model.
3. Open sketches/IMU_Capture/IMU_Capture.ino. Set NANO_SENSE_REV2 to 1 for Rev2
   or 0 for the original board, then upload.
4. Install Python 3 and run `python -m pip install -r requirements.txt` from
   the repository root. On Windows, you can use `py` in place of `python`.
5. Close Arduino Serial Monitor and run `python collect_data.py --list-ports`.
   If the port is unclear, compare the list before and after connecting the
   board. Connect one board at a time during collection.
