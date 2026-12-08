# TinyML-Based Gym Exercise Recognition and Knowledge Sharing System

## 📌 Project Overview
This project develops an on-device Machine Learning system using the Arduino Nano 33 BLE Sense to recognize gym exercises (Biceps Curl and Lateral Raise). We collected IMU data (accelerometer and gyroscope) from 4 different team members to train a 1D Convolutional Neural Network (1D CNN). The trained model is then converted to TensorFlow Lite format and deployed directly onto the microcontroller for real-time inference.

## 🛠️ Hardware & Software Requirements
*   **Hardware**: Arduino Nano 33 BLE Sense (Original version).
*   **Arduino Libraries**: `Arduino_LSM9DS1` (for IMU), `ArduTFLite` (for on-device inference).
*   **Python Environment**: VS Code with Jupyter extension, `pandas`, `tensorflow`, `scikit-learn` (for local data processing and training).

## 📂 Repository Structure
*   📁 **`Arduino/IMU_BLE_Sender`**: Arduino code for wireless data collection. Reads IMU data and sends it over BLE.
*   📁 **`Arduino/IMU_Classifier`**: The final deployment code. Includes `model.h` and performs real-time inference.
*   📁 **`receive_ble`**: 
    *   `receive_ble.py`: Python script to connect to the Arduino via Bluetooth and automatically save the incoming IMU data into a `.csv` file.
    *   `Train_Model.ipynb`: The Jupyter notebook used for data windowing, training the 1D CNN, and exporting to TFLite.

---

## 🚀 Step-by-Step Workflow

### 1. Data Collection
1. Flash `IMU_BLE_Sender.ino` to the Arduino Nano 33 BLE Sense.
2. Power the board using a power bank (so it can be strapped to the wrist).
3. Run the Python receiver on your PC:
   ```bash
   python receive_ble.py
