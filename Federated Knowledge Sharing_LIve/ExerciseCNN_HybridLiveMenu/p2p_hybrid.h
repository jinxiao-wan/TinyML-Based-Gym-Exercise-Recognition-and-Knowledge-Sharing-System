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
  if (!p2pRequest(req, rep, 'N', 0, nullptr, 0, reply, 7)) return false;
  uint32_t remoteUpdates;
  memcpy(&remoteUpdates, reply + 3, sizeof(remoteUpdates));
  if (!updates || !remoteUpdates) return false;
  // The original experiment uses the same epoch count for both boards,
  // so local SGD update counts are proportional to local window counts.
  const double total = double(updates) + double(remoteUpdates);
  const uint8_t *local = reinterpret_cast<const uint8_t *>(&model);
  // Stage all aggregated parameters in the existing RAM buffer.
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'R', i, nullptr, 0, reply, 19)) return false;
    float a[CHUNK], b[CHUNK];
    memcpy(a, local + i * sizeof(float), sizeof(a));
    memcpy(b, reply + 3, sizeof(b));
    for (int j = 0; j < CHUNK; ++j) {
      const float v = float((double(updates)*a[j] + double(remoteUpdates)*b[j])/total);
      if (!isfinite(v)) return false;
      incomingModel[i+j] = v;
    }
  }
  if (!p2pRequest(req, rep, 'B', 0, nullptr, 0, reply, 3)) return false;
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'W', i, incomingModel+i, CHUNK*sizeof(float), reply, 3)) return false;
  }
  // Verify all staged bytes on B before committing.
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'S', i, nullptr, 0, reply, 19)) return false;
    if (memcmp(reply+3, incomingModel+i, CHUNK*sizeof(float))) return false;
  }
  if (!p2pRequest(req, rep, 'C', 0, nullptr, 0, reply, 3)) return false;
  // Verify B's installed model before committing A.
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'R', i, nullptr, 0, reply, 19)) return false;
    if (memcmp(reply+3, incomingModel+i, CHUNK*sizeof(float))) return false;
  }
  memcpy(&model, incomingModel, sizeof(model));
  return true;
}

static bool p2pPrototypeAggregate(BLEDevice &peer) {
  BLECharacteristic req = peer.characteristic("dc280002-f567-4aaa-ac21-c53391aa7800");
  BLECharacteristic rep = peer.characteristic("dc280003-f567-4aaa-ac21-c53391aa7800");
  if (!req || !rep || !req.canWrite() || !rep.canRead()) return false;
  uint8_t reply[19];
  float remote[PROTO_SIZE];
  for (int i = PROTO_START; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'R', i, nullptr, 0, reply, 19)) return false;
    memcpy(remote + i - PROTO_START, reply + 3, CHUNK * sizeof(float));
  }
  const int countOffset = CLASSES * H2;
  for (int k = 0; k < CLASSES; ++k) {
    const float a = model.outputBias[k], b = remote[countOffset + k];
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
  BLE.scanForName("GymHybrid-B");
  const unsigned long start = millis();
  while (millis() - start < 20000UL) {
    BLE.poll();
    BLEDevice peer = BLE.available();
    if (!peer) { delay(10); continue; }
    BLE.stopScan();
    if (!peer.connect()) return false;
    const bool ok = peer.discoverAttributes() &&
                    (prototypeMode ? p2pPrototypeAggregate(peer) : p2pAggregate(peer));
    if (ok && !prototypeMode) sharedEncoderReady = true;
    peer.disconnect();
    return ok;
  }
  BLE.stopScan();
  return false;
}
