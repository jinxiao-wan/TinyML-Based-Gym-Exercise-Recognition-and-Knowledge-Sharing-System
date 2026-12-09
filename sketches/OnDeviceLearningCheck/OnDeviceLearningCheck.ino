#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Softmax classifier: 119 x 6 samples -> six means and six standard deviations
// -> four class probabilities. The classifier has no hidden layers.
constexpr int WINDOW_SIZE = 119;
constexpr int AXES = 6;
constexpr int FEATURES = 12;
constexpr int CLASSES = 4;
constexpr float LEARNING_RATE = 0.1f;

// Order: bench press, overhead press, bicep curl, lateral raise.
float weights[CLASSES][FEATURES] = {};
float biases[CLASSES] = {};
unsigned long updateCount = 0;

void predict(const float features[], float probabilities[]) {
  for (int k = 0; k < CLASSES; ++k) {
    probabilities[k] = biases[k];
    for (int j = 0; j < FEATURES; ++j) {
      probabilities[k] += weights[k][j] * features[j];
    }
  }

  float largest = probabilities[0];
  for (int k = 1; k < CLASSES; ++k) {
    largest = fmaxf(largest, probabilities[k]);
  }

  float total = 0.0f;
  for (int k = 0; k < CLASSES; ++k) {
    probabilities[k] = expf(probabilities[k] - largest);
    total += probabilities[k];
  }
  for (int k = 0; k < CLASSES; ++k) {
    probabilities[k] /= total;
  }
}

void printValues(const char *title, const float values[], int count) {
  Serial.print(title);
  for (int i = 0; i < count; ++i) {
    Serial.print(i == 0 ? " " : ", ");
    Serial.print(values[i], 6);
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(3000);
}

void loop() {
  if (!Serial.available()) return;
  String command = Serial.readStringUntil('\n');
  command.trim();
  if (command == "RESET") {
    memset(weights, 0, sizeof(weights));
    memset(biases, 0, sizeof(biases));
    updateCount = 0;
    Serial.println("RESET OK");
    return;
  }
  const bool predictOnly = command == "PREDICT";
  if (!predictOnly && (command.length() != 1 || command[0] < '0' || command[0] > '3')) {
    Serial.println("ERROR: expected label 0-3");
    return;
  }
  const int label = predictOnly ? -1 : command[0] - '0';
  Serial.println("READY");

  float sum[AXES] = {};
  float sumSquares[AXES] = {};
  for (int row = 0; row < WINDOW_SIZE; ++row) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    const char *cursor = line.c_str();
    for (int axis = 0; axis < AXES; ++axis) {
      char *end;
      float value = strtof(cursor, &end);
      const char separator = axis == AXES - 1 ? '\0' : ',';
      if (end == cursor || *end != separator || !isfinite(value)) {
        Serial.println("ERROR: expected six numeric values");
        return;
      }

      // Scale acceleration (g) and angular velocity (degrees/s).
      value /= axis < 3 ? 4.0f : 2000.0f;
      sum[axis] += value;
      sumSquares[axis] += value * value;
      if (axis < AXES - 1) cursor = end + 1;
    }
    Serial.println("OK");
  }

  // Feature order: six means, then six standard deviations.
  float features[FEATURES];
  for (int axis = 0; axis < AXES; ++axis) {
    const float mean = sum[axis] / WINDOW_SIZE;
    const float variance = sumSquares[axis] / WINDOW_SIZE - mean * mean;
    features[axis] = mean;
    features[AXES + axis] = sqrtf(fmaxf(0.0f, variance));
  }
  float probabilities[CLASSES];
  predict(features, probabilities);
  if (predictOnly) {
    printValues("Prediction", probabilities, CLASSES);
    Serial.print("Update ");
    Serial.println(updateCount);
    return;
  }
  printValues("Features", features, FEATURES);
  printValues("Before", probabilities, CLASSES);

  // One gradient descent update on the Arduino.
  for (int k = 0; k < CLASSES; ++k) {
    const float target = k == label ? 1.0f : 0.0f;
    const float error = probabilities[k] - target;
    for (int j = 0; j < FEATURES; ++j) {
      weights[k][j] -= LEARNING_RATE * error * features[j];
    }
    biases[k] -= LEARNING_RATE * error;
  }

  predict(features, probabilities);
  printValues("After", probabilities, CLASSES);
  Serial.print("Update ");
  Serial.println(++updateCount);
  printValues("Biases", biases, CLASSES);
  for (int k = 0; k < CLASSES; ++k) {
    Serial.print("Weights ");
    Serial.print(k);
    printValues("", weights[k], FEATURES);
  }
}
