#include <Arduino.h>
#include <ArduinoBLE.h>
#include <string.h>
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
struct Model {
  float kernel1[H1 * 3 * AXES], bias1[H1];
  float kernel2[H2 * 3 * H1], bias2[H2];
  float dense[H2 * H2], denseBias[H2];
  float output[CLASSES * H2], outputBias[CLASSES];
};

Model model;
constexpr int PARAMETERS = 3060;
constexpr int CHUNK = 4;
// Last 132 floats: four 32-D sums and four sample counts.
constexpr int PROTO_SIZE = CLASSES * H2 + CLASSES;
constexpr int PROTO_START = PARAMETERS - PROTO_SIZE;
static_assert(PROTO_START % CHUNK == 0 && PROTO_SIZE % CHUNK == 0, "Prototype alignment");
static_assert(sizeof(Model) == PARAMETERS * 4 && sizeof(float) == 4, "Unexpected model layout");
float incomingModel[PARAMETERS];
int received = 0;
bool receiving = false;
bool bleStarted = false;

BLEService modelService("dc280001-f567-4aaa-ac21-c53391aa7800");
BLECharacteristic modelRequest("dc280002-f567-4aaa-ac21-c53391aa7800", BLEWrite, 19);
BLECharacteristic modelReply("dc280003-f567-4aaa-ac21-c53391aa7800", BLERead, 19);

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
  initWeights(model.kernel1, H1 * 3 * AXES, 3 * AXES, 3 * H1);
  initWeights(model.kernel2, H2 * 3 * H1, 3 * H1, 3 * H2);
  initWeights(model.dense, H2 * H2, H2, H2);
  for (float &v : model.output) v = 0.0f;
  for (float &b : model.bias1) b = 0;
  for (float &b : model.bias2) b = 0;
  for (float &b : model.denseBias) b = 0;
  for (float &b : model.outputBias) b = 0;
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
  convPool(input, AXES, H1, P1, model.kernel1, model.bias1, pool1, picks1);
  convPool(pool1, H1, H2, P2, model.kernel2, model.bias2, pool2, picks2);
  for (int j = 0; j < H2; ++j) {
    float sum = 0;
    for (int t = 0; t < P2; ++t) sum += pool2[t * H2 + j];
    average[j] = sum / P2;
  }
  for (int k = 0; k < H2; ++k) {
    float z = model.denseBias[k];
    for (int j = 0; j < H2; ++j) z += model.dense[k * H2 + j] * average[j];
    const float keep = training ? (uniform() < 0.2f ? 0.0f : 1.25f) : 1.0f;
    hiddenScale[k] = z > 0 ? keep : 0;
    hidden[k] = fmaxf(0, z) * keep;
  }
  // Cosine similarity to the mean of unit-normalized embeddings.
  // Unobserved classes have no prototype and cannot win the prediction.
  float largest = -INFINITY;
  int known = 0;
  float norm2 = 0.0f;
  for (float v : hidden) norm2 += v * v;
  const float norm = sqrtf(norm2);
  for (int k = 0; k < CLASSES; ++k) {
    p[k] = -INFINITY;
    if (model.outputBias[k] <= 0.0f) continue;
    float dot = 0.0f, sq = 0.0f;
    for (int j = 0; j < H2; ++j) {
      float v = model.output[k * H2 + j];
      dot += hidden[j] * v;
      sq += v * v;
    }
    float sim = (norm > 1e-12f && sq > 1e-24f) ? dot / (norm * sqrtf(sq)) : 0.0f;
    p[k] = sim / 0.1f;
    largest = fmaxf(largest, p[k]);
    ++known;
  }
  if (!known) {
    for (int k = 0; k < CLASSES; ++k) p[k] = 1.0f / CLASSES;
    return;
  }
  float total = 0.0f;
  for (int k = 0; k < CLASSES; ++k) {
    p[k] = model.outputBias[k] > 0.0f ? expf(p[k] - largest) : 0.0f;
    total += p[k];
  }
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
  // Use exactly the same deterministic CNN embedding at training and inference.
  forward(p, false);
  float norm2 = 0.0f;
  for (float v : hidden) norm2 += v * v;
  float inv = norm2 > 1e-24f ? 1.0f / sqrtf(norm2) : 0.0f;
  for (int j = 0; j < H2; ++j)
    model.output[label * H2 + j] += hidden[j] * inv;
  model.outputBias[label] += 1.0f;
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

// Packets contain a command, a little-endian float index, and up to four floats.
void pollModelBle() {
  BLE.poll();
  if (!modelRequest.written()) return;
  uint8_t packet[19] = {};
  const int length = modelRequest.readValue(packet, sizeof(packet));
  const uint8_t op = packet[0];
  const int index = packet[1] | (packet[2] << 8);
  uint8_t reply[19] = {op, packet[1], packet[2]};
  int replyLength = 3;

  if (length == 3 && op == 'N' && index == 0) {
    const uint32_t count = static_cast<uint32_t>(updates);
    memcpy(reply + 3, &count, sizeof(count));
    replyLength = 7;
  } else if (length == 3 && op == 'B' && index == 0) {
    received = PROTO_START;
    receiving = true;
  } else if (length == 19 && op == 'W' && receiving &&
             index == received && index <= PARAMETERS - CHUNK) {
    float chunk[CHUNK];
    memcpy(chunk, packet + 3, sizeof(chunk));
    for (float value : chunk) {
      if (!isfinite(value)) {
        reply[0] = 'E';
        modelReply.writeValue(reply, replyLength);
        return;
      }
    }
    memcpy(incomingModel + index, chunk, sizeof(chunk));
    received += CHUNK;
  } else if (length == 3 && (op == 'R' || (op == 'S' && receiving && received == PARAMETERS)) &&
             index % CHUNK == 0 && index <= PARAMETERS - CHUNK) {
    const auto *bytes = op == 'R'
        ? reinterpret_cast<const uint8_t *>(&model)
        : reinterpret_cast<const uint8_t *>(incomingModel);
    memcpy(reply + 3, bytes + 4 * index, 4 * CHUNK);
    replyLength = 19;
  } else if (length == 3 && op == 'C' && index == 0 &&
             receiving && received == PARAMETERS) {
    memcpy(reinterpret_cast<uint8_t *>(&model) + PROTO_START * sizeof(float),
           incomingModel + PROTO_START, PROTO_SIZE * sizeof(float));
    receiving = false;
  } else {
    reply[0] = 'E';
  }
  modelReply.writeValue(reply, replyLength);
}

#include "p2p_prototype.h"

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(3000);
  resetModel();
}

void loop() {
  if (bleStarted) pollModelBle();
  if (!Serial.available()) return;
  String command = Serial.readStringUntil('\n');
  command.trim();
  if (command == "P2P SHARE") {
    Serial.println(p2pShare() ? "P2P OK" : "ERROR: P2P failed; reset both boards before rerun");
    return;
  }
  if (command == "BLE A" || command == "BLE B") {
    if (bleStarted || !BLE.begin()) {
      Serial.println("ERROR: BLE already started or unavailable; reset the board");
      return;
    }
    BLE.setLocalName(command == "BLE A" ? "GymCNN-A" : "GymCNN-B");
    BLE.setAdvertisedService(modelService);
    modelService.addCharacteristic(modelRequest);
    modelService.addCharacteristic(modelReply);
    BLE.addService(modelService);
    const uint8_t empty[] = {0, 0, 0};
    modelReply.writeValue(empty, sizeof(empty));
    bleStarted = BLE.advertise();
    Serial.println(bleStarted ? "BLE READY" : "ERROR: BLE advertising failed");
    return;
  }
  if (command == "CNN RESET") {
    resetModel();
    Serial.println("PROTO READY");
    return;
  }
  const bool predictOnly = command == "PREDICT";
  if (!predictOnly && (command.length() != 1 || command[0] < '0' || command[0] > '3')) {
    Serial.println("ERROR: expected CNN RESET, BLE A/B, PREDICT, or label 0-3");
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
