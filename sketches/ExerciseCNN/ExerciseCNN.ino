#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

// 119 x 6 -> Conv(16), ReLU, max pool -> Conv(32), ReLU, max pool
// -> global average pool -> Dense(32), ReLU, training dropout -> four-class softmax.
constexpr int WINDOW = 119;
constexpr int AXES = 6;
constexpr int H1 = 16;
constexpr int H2 = 32;
constexpr int P1 = 58;
constexpr int P2 = 28;
constexpr int CLASSES = 4;
constexpr float LR = 0.003f;

float input[WINDOW * AXES];
float pool1[P1 * H1], pool2[P2 * H2];
float grad1[P1 * H1], grad2[P2 * H2];
uint8_t picks1[P1 * H1], picks2[P2 * H2];
float kernel1[H1 * 3 * AXES], bias1[H1];
float kernel2[H2 * 3 * H1], bias2[H2];
float dense[H2 * H2], denseBias[H2];
float output[CLASSES * H2], outputBias[CLASSES];
float average[H2], hidden[H2], hiddenScale[H2];
unsigned long updates = 0;
uint32_t randomState = 42;

float uniform() {
  randomState ^= randomState << 13;
  randomState ^= randomState >> 17;
  randomState ^= randomState << 5;
  return (randomState >> 8) * (1.0f / 16777216.0f);
}

void initWeights(float *weights, int count, int fanIn, int fanOut) {
  const float bound = sqrtf(6.0f / (fanIn + fanOut));
  for (int i = 0; i < count; ++i) weights[i] = bound * (2 * uniform() - 1);
}

void resetModel() {
  randomState = 42;
  initWeights(kernel1, H1 * 3 * AXES, 3 * AXES, 3 * H1);
  initWeights(kernel2, H2 * 3 * H1, 3 * H1, 3 * H2);
  initWeights(dense, H2 * H2, H2, H2);
  initWeights(output, CLASSES * H2, H2, CLASSES);
  for (float &b : bias1) b = 0;
  for (float &b : bias2) b = 0;
  for (float &b : denseBias) b = 0;
  for (float &b : outputBias) b = 0;
  updates = 0;
}

void convPool(const float *x, int channels, int filters, int steps,
              const float *weights, const float *bias, float *pooled, uint8_t *picks) {
  const int width = 3 * channels;
  for (int t = 0; t < steps; ++t) {
    for (int k = 0; k < filters; ++k) {
      float left = bias[k], right = bias[k];
      for (int j = 0; j < width; ++j) {
        const float w = weights[k * width + j];
        left += w * x[2 * t * channels + j];
        right += w * x[(2 * t + 1) * channels + j];
      }
      const int i = t * filters + k;
      picks[i] = right > left;
      pooled[i] = fmaxf(0, fmaxf(left, right));
    }
  }
}

void forward(float *p, bool training) {
  convPool(input, AXES, H1, P1, kernel1, bias1, pool1, picks1);
  convPool(pool1, H1, H2, P2, kernel2, bias2, pool2, picks2);
  for (int j = 0; j < H2; ++j) {
    float sum = 0;
    for (int t = 0; t < P2; ++t) sum += pool2[t * H2 + j];
    average[j] = sum / P2;
  }
  for (int k = 0; k < H2; ++k) {
    float z = denseBias[k];
    for (int j = 0; j < H2; ++j) z += dense[k * H2 + j] * average[j];
    const float keep = training ? (uniform() < 0.2f ? 0.0f : 1.25f) : 1.0f;
    hiddenScale[k] = z > 0 ? keep : 0;
    hidden[k] = fmaxf(0, z) * keep;
  }
  float largest = -INFINITY;
  for (int k = 0; k < CLASSES; ++k) {
    p[k] = outputBias[k];
    for (int j = 0; j < H2; ++j) p[k] += output[k * H2 + j] * hidden[j];
    largest = fmaxf(largest, p[k]);
  }
  float total = 0;
  for (int k = 0; k < CLASSES; ++k) total += (p[k] = expf(p[k] - largest));
  for (int k = 0; k < CLASSES; ++k) p[k] /= total;
}

void updateConv(const float *x, int channels, int filters, int steps,
                const float *pooled, const uint8_t *picks, const float *incoming,
                float *weights, float *bias, float *dx) {
  const int width = 3 * channels;
  static float dw[3 * H1 * H2];
  for (int i = 0; i < filters * width; ++i) dw[i] = 0;
  if (dx) for (int i = 0; i < P1 * H1; ++i) dx[i] = 0;
  for (int t = 0; t < steps; ++t) {
    for (int k = 0; k < filters; ++k) {
      const int i = t * filters + k;
      if (pooled[i] <= 0) continue;
      const float g = incoming[i];
      bias[k] -= LR * g;
      const int start = (2 * t + picks[i]) * channels;
      for (int j = 0; j < width; ++j) {
        const int w = k * width + j;
        if (dx) dx[start + j] += weights[w] * g;
        dw[w] += x[start + j] * g;
      }
    }
  }
  for (int i = 0; i < filters * width; ++i) weights[i] -= LR * dw[i];
}

void learn(int label) {
  float p[CLASSES];
  forward(p, true);
  float dHidden[H2] = {}, dAverage[H2] = {};
  for (int k = 0; k < CLASSES; ++k) {
    const float g = p[k] - (k == label ? 1.0f : 0.0f);
    outputBias[k] -= LR * g;
    for (int j = 0; j < H2; ++j) {
      const int w = k * H2 + j;
      dHidden[j] += output[w] * g;
      output[w] -= LR * hidden[j] * g;
    }
  }
  for (int k = 0; k < H2; ++k) {
    const float g = dHidden[k] * hiddenScale[k];
    denseBias[k] -= LR * g;
    for (int j = 0; j < H2; ++j) {
      const int w = k * H2 + j;
      dAverage[j] += dense[w] * g;
      dense[w] -= LR * average[j] * g;
    }
  }
  for (int i = 0; i < P2 * H2; ++i) grad2[i] = dAverage[i % H2] / P2;
  updateConv(pool1, H1, H2, P2, pool2, picks2, grad2, kernel2, bias2, grad1);
  updateConv(input, AXES, H1, P1, pool1, picks1, grad1, kernel1, bias1, nullptr);
  ++updates;
}

void report(const char *name) {
  float p[CLASSES];
  forward(p, false);
  Serial.print(name);
  for (int k = 0; k < CLASSES; ++k) {
    Serial.print(k ? ", " : " ");
    Serial.print(p[k], 6);
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(3000);
  resetModel();
}

void loop() {
  if (!Serial.available()) return;
  String command = Serial.readStringUntil('\n');
  command.trim();
  if (command == "CNN RESET") {
    resetModel();
    Serial.println("CNN READY");
    return;
  }
  const bool predictOnly = command == "PREDICT";
  if (!predictOnly && (command.length() != 1 || command[0] < '0' || command[0] > '3')) {
    Serial.println("ERROR: expected CNN RESET, PREDICT, or label 0-3");
    return;
  }

  Serial.println("READY");
  for (int row = 0; row < WINDOW; ++row) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    const char *cursor = line.c_str();
    for (int axis = 0; axis < AXES; ++axis) {
      char *end;
      const float value = strtof(cursor, &end);
      if (end == cursor || *end != (axis == AXES - 1 ? '\0' : ',') || !isfinite(value)) {
        Serial.println("ERROR: expected six numeric values");
        return;
      }
      input[row * AXES + axis] = value / (axis < 3 ? 4.0f : 2000.0f);
      cursor = end + (axis < AXES - 1);
    }
    Serial.println("OK");
  }
  if (predictOnly) {
    report("Prediction");
  } else {
    report("Before");
    learn(command[0] - '0');
    report("After");
  }
  Serial.print("Update ");
  Serial.println(updates);
}
