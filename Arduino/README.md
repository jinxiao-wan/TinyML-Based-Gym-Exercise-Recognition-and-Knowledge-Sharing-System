# TinyML-Based Gym Exercise Recognition and Knowledge Sharing System

## 📌 Project Overview
This project aims to develop a wearable strength-training assistant using IMU data and lightweight machine learning (TinyML). The system recognizes specific exercises and runs entirely on-device (Arduino Nano 33 BLE Sense). Furthermore, we explore the feasibility of Federated Learning to share model weights between devices via Bluetooth (BLE).

## 📂 Repository Structure
*   📁 **`Arduino/IMU_BLE_Sender`**: Arduino code used for collecting IMU data and streaming it to the PC via Bluetooth.
*   📁 **`Arduino/IMU_Classifier`**: The final deployment code. It uses the trained `model.h` to perform real-time on-device inference.
*   📁 **`receive_ble`**: 
    *   `BLE_Data_Collector.py`: Python script running on the PC to receive and save BLE data as CSV.
    *   `Train_Model.ipynb`: Jupyter Notebook used for data preprocessing, 1D CNN model training, and exporting to TFLite format.
    *   `data.zip`: The collected dataset.
*   📁 **`exercises`, `notebooks`, `sketches`**: (如果有用，保留这行；如果没用，可以删掉这行) Additional experiment files and course materials.

## 🏋️ Recognized Exercises (Classes)
1. Biceps Curl
2. Lateral Raise
*(Add more classes if the project expands)*

## 🚀 Quick Start
1. **Data Collection**: Flash `IMU_BLE_Sender.ino` to the board. Run `BLE_Data_Collector.py` on your PC and perform the exercises.
2. **Model Training**: Upload the CSV files to Google Colab and run `Train_Model.ipynb` to generate the `model.h` file.
3. **Deployment**: Put `model.h` in the `IMU_Classifier` folder, flash it to the board, and open the Serial Monitor to see real-time predictions.

## 👥 Team Members
*   Yingnan Cui
*   Yini Wu
*   Jinxiao Wan
*   Mohsin Ahmad
