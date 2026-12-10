#pragma once
// Direct Arduino-to-Arduino FedAvg extension for ExerciseCNN.
// Included after the existing pollModelBle() definition.
static bool p2pRadioReady = false;

// Request/response uses the original 19-byte wire protocol.
static bool p2pRequest(BLECharacteristic &req, BLECharacteristic &rep,
                       uint8_t op, int index, const void *payload,
                       int payloadLen, uint8_t *response, int expectedLen) {
  uint8_t packet[19] = {op, uint8_t(index), uint8_t(index >> 8)};
  if (payloadLen) memcpy(packet + 3, payload, payloadLen);
  if (!req.writeValue(packet, 3 + payloadLen, true)) return false;
  const unsigned long start = millis();
  while (millis() - start < 5000UL) {
    BLE.poll();
    int n = rep.readValue(response, 19);
    if (n >= 3 && response[1] == packet[1] && response[2] == packet[2]) {
      if (response[0] == 'E') return false;
      if (response[0] == op && n == expectedLen) return true;
    }
    delay(10);
  }
  return false;
}

static bool p2pAggregate(BLEDevice &peer) {
  BLECharacteristic req = peer.characteristic("dc280002-f567-4aaa-ac21-c53391aa7800");
  BLECharacteristic rep = peer.characteristic("dc280003-f567-4aaa-ac21-c53391aa7800");
  if (!req || !rep || !req.canWrite() || !rep.canRead()) return false;
  uint8_t reply[19];
  float remote[PROTO_SIZE];
  for (int i = PROTO_START; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'R', i, nullptr, 0, reply, 19)) return false;
    memcpy(remote + i - PROTO_START, reply + 3, CHUNK * sizeof(float));
  }
  const float *localCounts = model.outputBias;
  const int countOffset = CLASSES * H2;
  // This experiment deliberately partitions labels. Fail rather than double
  // count already shared prototypes or overwrite local class knowledge.
  for (int k = 0; k < CLASSES; ++k) {
    const float a = localCounts[k], b = remote[countOffset + k];
    if (!isfinite(a) || !isfinite(b) || a < 0 || b < 0 ||
        (a > 0 && b > 0) || (a == 0 && b == 0)) return false;
    const float *chosen = a > 0 ? model.output + k * H2 : remote + k * H2;
    for (int j = 0; j < H2; ++j) {
      if (!isfinite(chosen[j])) return false;
      incomingModel[PROTO_START + k * H2 + j] = chosen[j];
    }
    incomingModel[PROTO_START + countOffset + k] = a > 0 ? a : b;
  }
  if (!p2pRequest(req, rep, 'B', 0, nullptr, 0, reply, 3)) return false;
  for (int i = PROTO_START; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'W', i, incomingModel + i, CHUNK * sizeof(float), reply, 3)) return false;
  }
  for (int i = PROTO_START; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'S', i, nullptr, 0, reply, 19)) return false;
    if (memcmp(reply + 3, incomingModel + i, CHUNK * sizeof(float))) return false;
  }
  if (!p2pRequest(req, rep, 'C', 0, nullptr, 0, reply, 3)) return false;
  for (int i = PROTO_START; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'R', i, nullptr, 0, reply, 19)) return false;
    if (memcmp(reply + 3, incomingModel + i, CHUNK * sizeof(float))) return false;
  }
  memcpy(reinterpret_cast<uint8_t *>(&model) + PROTO_START * sizeof(float),
         incomingModel + PROTO_START, PROTO_SIZE * sizeof(float));
  return true;
}

static bool p2pShare() {
  if (bleStarted || !updates) return false;
  if (!p2pRadioReady) {
    if (!BLE.begin()) return false;
    p2pRadioReady = true;
  }
  BLE.scanForName("GymCNN-B");
  const unsigned long start = millis();
  while (millis() - start < 20000UL) {
    BLE.poll();
    BLEDevice peer = BLE.available();
    if (!peer) { delay(10); continue; }
    BLE.stopScan();
    if (!peer.connect()) return false;
    const bool ok = peer.discoverAttributes() && p2pAggregate(peer);
    peer.disconnect();
    return ok;
  }
  BLE.stopScan();
  return false;
}
