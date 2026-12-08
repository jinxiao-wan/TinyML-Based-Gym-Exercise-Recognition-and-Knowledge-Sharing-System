# TinyML-Based Gym Exercise Recognition and Knowledge Sharing System

## 📌 Project Overview
This project develops an on-device Machine Learning system using the Arduino Nano 33 BLE Sense to recognize gym exercises (Biceps Curl and Lateral Raise). We collected IMU data (accelerometer and gyroscope) from 4 different team members to train a 1D Convolutional Neural Network (1D CNN). The trained model is then converted to TensorFlow Lite format and deployed directly onto the microcontroller for real-time inference.

## 🛠️ Hardware & Software Requirements
* **Hardware**: Arduino Nano 33 BLE Sense (Original version).
* **Arduino Libraries**: `Arduino_LSM9DS1` (for IMU), `ArduTFLite` (for on-device inference).
* **Python Environment**: VS Code with Jupyter extension, `pandas`, `tensorflow`, `scikit-learn` (for local data processing and training).

## 📂 Repository Structure
* 📁 **`Arduino/IMU_BLE_Sender`**: Arduino code for wireless data collection. Reads IMU data and sends it over BLE.
* 📁 **`Arduino/IMU_Classifier`**: The final deployment code. Includes `model.h` and performs real-time inference.
* 📁 **`receive_ble`**: 
  * `receive_ble.py`: Python script to connect to the Arduino via Bluetooth and automatically save the incoming IMU data into a `.csv` file.
  * `Train_Model.ipynb`: The Jupyter notebook used for data windowing, training the 1D CNN, and exporting to TFLite.

---

## 🚀 Step-by-Step Workflow

### 1. Data Collection
1. Flash `IMU_BLE_Sender.ino` to the Arduino Nano 33 BLE Sense.
2. Power the board using a power bank (so it can be strapped to the wrist).
3. Run the Python receiver on your PC:
   ```bash
   python receive_ble.py
   ```
4. Perform the exercise (e.g., Biceps Curl) for 1-2 minutes. The script will automatically save the data to `data.csv`.
5. Rename the file (e.g., `person1_BC.csv`) and repeat for all 4 team members and both exercises.

### 2. Model Training (VS Code / Local Environment)
1. Ensure you have the required Python libraries installed locally:
   ```bash
   pip install tensorflow pandas scikit-learn matplotlib
   ```
2. Open `Train_Model.ipynb` in VS Code. Ensure all your collected `.csv` files (e.g., `yingnan BC.csv`, `mohsin LR.csv`) are placed in the same folder as the notebook (or update the file paths in the code accordingly).
3. Run the notebook cells sequentially. The code performs the following:
   * **Windowing**: Cuts the time-series data into overlapping windows of 119 samples (approx. 1.14 seconds at 104Hz) with a step size of 60.
   * **Normalization**: Scales accelerometer data to `[-4g, 4g]` and gyroscope to `[-2000, 2000]` dps.
   * **Training**: Trains a lightweight 1D CNN.
   * **CRITICAL NOTE**: We do not use `tf.lite.Optimize.DEFAULT` (Int8 Quantization) during model conversion. The ArduTFLite CMSIS-NN backend on the Nano 33 BLE does not support "Hybrid Models" (Float32 compute + Int8 weights), which will cause a `Node CONV_2D failed to invoke` error at runtime.
4. Locate the generated `model.h` file in the local directory.

### 3. On-Device Deployment
1. Move the generated `model.h` into the `Arduino/IMU_Classifier` folder, replacing the old one.
2. Open `IMU_Classifier.ino` in Arduino IDE.
3. **Memory Optimization**: Due to the limited 256KB RAM of the Nano 33 BLE, we set `constexpr int tensorArenaSize = 32 * 1024;` (32KB) to prevent memory overflow errors.
4. Flash the code to the board. Open the Serial Monitor (9600 baud) to see real-time predictions (Confidence scores for BC and LR).

## 📈 Results & Future Work
* **Current State**: The model achieves high accuracy in distinguishing between Biceps Curls and Lateral Raises across different users, proving the effectiveness of the 1D CNN in extracting local time-series features.
* **Future Work (Federated Learning)**: Instead of centralizing the data, we plan to explore sharing model weights between two separate Arduino boards via BLE. By averaging the weights, both boards can collaboratively learn a global model without exposing local user data.
